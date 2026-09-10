import collections
import io
import json
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from transformers import pipeline
import asyncio

# Resolve paths relative to this file's location
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "scam_detector"

app = FastAPI(title="Vishing Detection Engine")

# Explicitly permit CORS across tunnels and devices
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device & Models Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading engine on: {device}")

# Whisper large-v3-turbo
whisper_model = WhisperModel("large-v3-turbo", device=device, compute_type="float16")

# Fine-tuned DistilBERT / DeBERTa intent classifier
threat_classifier = pipeline(
    "text-classification",
    model=str(MODEL_DIR),
    device=0 if device == "cuda" else -1
)

CONTEXT_PROMPT = (
    "Indian caller discussing police, CBI, crime branch, customs parcel, "
    "Aadhaar card, PAN card, bank account freeze, OTP, fine, and urgent payment."
)

# WavLM microservice endpoint (runs on port 8001)
WAVLM_URL = "http://127.0.0.1:8001/detect-chunk"

# Persistent async HTTP client — reuses connections to WavLM
wavlm_client: httpx.AsyncClient = None


@app.on_event("startup")
async def _startup():
    global wavlm_client
    wavlm_client = httpx.AsyncClient(timeout=15.0)
    # Probe WavLM availability
    try:
        r = await wavlm_client.get("http://127.0.0.1:8001/health")
        info = r.json()
        print(f"WavLM service connected — device: {info.get('device', '?')}")
    except Exception as e:
        print(f"[WARN] WavLM service not reachable at startup: {e}")
        print("       Voice-clone detection will be unavailable until WavLM starts.")


@app.on_event("shutdown")
async def _shutdown():
    global wavlm_client
    if wavlm_client:
        await wavlm_client.aclose()


CHUNK_SECONDS = 5.0
TARGET_SAMPLE_RATE = 16000
CHUNK_SAMPLES = int(TARGET_SAMPLE_RATE * CHUNK_SECONDS)  # 80,000 samples for 5s at 16kHz
SILENCE_RMS_THRESHOLD = 0.003  # Below this is considered silence or background noise floor


class CallSession:
    """Manages call state, sliding context window, threat score latching, and 5-second audio accumulation."""
    def __init__(self, window_phrases: int = 4, alert_threshold: float = 0.85):
        self.buffer = collections.deque(maxlen=window_phrases)
        self.threat_score = 0.0
        self.alert_threshold = alert_threshold
        self.audio_accumulator = np.array([], dtype=np.float32)

    def add_audio(self, audio_data: np.ndarray) -> bool:
        """Append incoming audio frames. Returns True when at least 5 seconds are accumulated."""
        self.audio_accumulator = np.concatenate((self.audio_accumulator, audio_data))
        return len(self.audio_accumulator) >= CHUNK_SAMPLES

    def get_chunk(self) -> np.ndarray:
        """Extract a 5-second chunk and slide forward with 1.0s overlap for smooth transition."""
        chunk = self.audio_accumulator[:CHUNK_SAMPLES]
        overlap_samples = int(TARGET_SAMPLE_RATE * 1.0)
        self.audio_accumulator = self.audio_accumulator[CHUNK_SAMPLES - overlap_samples:]
        return chunk

    def evaluate_audio_chunk(self, audio_data: np.ndarray) -> dict:
        # 1. Transcribe & translate chunk to English
        segments, info = whisper_model.transcribe(
            audio_data,
            task="translate",
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            initial_prompt=CONTEXT_PROMPT
        )

        utterance = " ".join([s.text for s in segments]).strip()
        print(f"  [Whisper] Transcribed: \"{utterance}\" (lang={info.language})")
        if not utterance:
            return {
                "language": info.language,
                "instant_risk": 0.0,
                "threat_score": round(self.threat_score, 3),
                "status": "ALERT" if self.threat_score >= self.alert_threshold else "SAFE"
            }

        # 2. Maintain sliding window of caller phrases
        self.buffer.append(utterance)
        eval_context = " ".join(self.buffer)

        # 3. Predict threat on rolling context
        pred = threat_classifier(eval_context)[0]
        raw_scam_prob = pred["score"] if pred["label"] == "SCAM" else (1.0 - pred["score"])

        # 4. Latch & slow-decay logic (decay 5% per benign turn)
        self.threat_score = max(self.threat_score * 0.95, raw_scam_prob)
        status = "ALERT" if self.threat_score >= self.alert_threshold else "SAFE"

        return {
            "language": info.language,
            "instant_risk": round(raw_scam_prob, 3),
            "threat_score": round(self.threat_score, 3),
            "status": status
        }


async def _call_wavlm(raw_audio_bytes: bytes) -> dict:
    """Call the WavLM deepfake detector service. Returns fallback on error."""
    fallback = {"voice_clone_probability": None, "voice_verdict": "UNAVAILABLE"}
    try:
        response = await wavlm_client.post(
            WAVLM_URL,
            content=raw_audio_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        if response.status_code == 200:
            data = response.json()
            return {
                "voice_clone_probability": data.get("spoof_probability"),
                "voice_verdict": data.get("verdict", "UNAVAILABLE"),
            }
        return fallback
    except Exception as e:
        print(f"[WARN] WavLM call failed: {e}")
        return fallback


@app.websocket("/ws/stream")
@app.websocket("/ws")  # Supports both endpoint paths
async def call_stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    session = CallSession()
    print("Client connected: Active call session opened.")

    try:
        while True:
            # Use raw receive() to handle BOTH text and binary frames
            message = await websocket.receive()

            # Client disconnected
            if message.get("type") == "websocket.disconnect":
                print("Client sent disconnect frame.")
                break

            # ── Text frame (control / status message from app) ──
            if "text" in message:
                text_data = message["text"]
                print(f"[Info] Text frame received: {text_data[:200]}")
                # Optionally parse JSON control messages from the app
                try:
                    control = json.loads(text_data)
                    # Echo back an acknowledgement
                    await websocket.send_text(json.dumps({
                        "type": "ack",
                        "message": "Connected. Waiting for audio stream.",
                        "threat_score": round(session.threat_score, 3),
                        "status": "SAFE" if session.threat_score < session.alert_threshold else "ALERT",
                    }))
                except (json.JSONDecodeError, Exception):
                    pass
                continue

            # ── Binary frame (audio data) ──
            data = message.get("bytes")
            if not data or len(data) < 2:
                continue

            try:
                # 1. Try decoding as container (WAV)
                audio_buffer = io.BytesIO(data)
                try:
                    audio_array, _ = sf.read(audio_buffer, dtype="float32")
                except Exception:
                    # 2. Fallback: Parse raw 16-bit PCM bytes
                    # Ensure byte buffer is an even length (multiple of 2 for int16)
                    byte_len = len(data) - (len(data) % 2)
                    audio_array = np.frombuffer(data[:byte_len], dtype=np.int16).astype(np.float32) / 32768.0

                # Ensure mono channel
                if len(audio_array.shape) > 1:
                    audio_array = np.mean(audio_array, axis=1)

            except Exception as decode_err:
                print(f"[Warn] Audio decode error: {decode_err}")
                continue

            # Accumulate audio frames into the 5-second session buffer
            if not session.add_audio(audio_array):
                buffered_sec = len(session.audio_accumulator) / TARGET_SAMPLE_RATE
                print(f"  [Buffering] {buffered_sec:.1f}s / {CHUNK_SECONDS}s of audio...")
                continue

            # Full 5-second chunk ready for evaluation!
            eval_audio = session.get_chunk()
            rms = np.sqrt(np.mean(eval_audio**2))
            print(f"\n[Audio Window] 5.0s ready (samples={len(eval_audio)}, rms={rms:.5f})")

            # ── Silence Guard ──
            # If the 5s window is silent or digital zeros (e.g. mic muted, call inactive, or Android privacy zero-stream)
            if rms < SILENCE_RMS_THRESHOLD:
                print(f"  [Silence] Energy below threshold (rms={rms:.5f} < {SILENCE_RMS_THRESHOLD}). Skipping inference.")
                heartbeat = {
                    "language": None,
                    "instant_risk": 0.0,
                    "threat_score": round(session.threat_score, 3),
                    "status": "SAFE" if session.threat_score < session.alert_threshold else "ALERT",
                    "voice_clone_probability": 0.0,
                    "voice_verdict": "SILENCE",
                }
                payload = json.dumps(heartbeat)
                print(f"[→ Phone] {payload}")
                await websocket.send_text(payload)
                continue

            # ── Real Voice Detected: Run BOTH models in parallel ──
            # Task 1: Whisper translation + DistilBERT threat classification (threadpool)
            # Task 2: WavLM deepfake detection on 16kHz WAV bytes (HTTP microservice)
            wav_io = io.BytesIO()
            sf.write(wav_io, eval_audio, TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_16")
            wav_bytes = wav_io.getvalue()

            whisper_task = run_in_threadpool(session.evaluate_audio_chunk, eval_audio)
            wavlm_task = _call_wavlm(wav_bytes)

            whisper_result, wavlm_result = await asyncio.gather(
                whisper_task, wavlm_task
            )

            whisper_result["voice_clone_probability"] = wavlm_result["voice_clone_probability"]
            whisper_result["voice_verdict"] = wavlm_result["voice_verdict"]

            payload = json.dumps(whisper_result)
            print(f"[→ Phone] {payload}")
            await websocket.send_text(payload)

    except WebSocketDisconnect:
        print("Call session ended: Client disconnected.")
    except Exception as e:
        print(f"[Error] Session terminated with exception: {e}")

@app.get("/health")
def health_check():
    return {"status": "ready", "device": device}