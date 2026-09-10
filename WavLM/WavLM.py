import io
import torch
import torchaudio
import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# Graceful device selection — prefer CUDA, fall back to CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda:0")
    print(f"CUDA available — using {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("WARNING: No CUDA GPU detected, running WavLM on CPU (slower)")

app = FastAPI(title="WavLM Base+ Deepfake Detector")

# CORS — allow the main server and any frontend to reach us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "DavidCombei/wavLM-base-Deepfake_V2"

print(f"Loading {MODEL_ID} to {DEVICE}...")
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)

model.to(DEVICE)
if DEVICE.type == "cuda":
    model.half()
model.eval()

TARGET_SAMPLE_RATE = 16000
WINDOW_SECONDS = 3.0
WINDOW_SAMPLES = int(TARGET_SAMPLE_RATE * WINDOW_SECONDS)


def prepare_audio(file_bytes: bytes) -> torch.Tensor:
    """Decode arbitrary audio bytes to a 16 kHz mono float32 tensor."""
    # 1. Try PyAV (universal decoder for m4a, mp3, wav, etc.)
    try:
        import av
        container = av.open(io.BytesIO(file_bytes))
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SAMPLE_RATE)
        frames = []
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                frames.append(rf.to_ndarray())
        if frames:
            audio = np.concatenate(frames, axis=1).squeeze(0)
            return torch.from_numpy(audio)
    except Exception:
        pass

    # 2. Try soundfile
    try:
        audio_array, sr = sf.read(io.BytesIO(file_bytes), dtype="float32")
        waveform = torch.from_numpy(audio_array)
        if waveform.ndim > 1:
            waveform = torch.mean(waveform, dim=-1)
    except Exception:
        # 3. Try torchaudio
        try:
            waveform, sr = torchaudio.load(io.BytesIO(file_bytes))
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            waveform = waveform.squeeze(0)
        except Exception:
            # 4. Last resort: raw 16-bit PCM at 16 kHz
            byte_len = len(file_bytes) - (len(file_bytes) % 2)
            waveform = torch.from_numpy(
                np.frombuffer(file_bytes[:byte_len], dtype=np.int16).astype(np.float32) / 32768.0
            )
            sr = TARGET_SAMPLE_RATE

    # Resample to 16 kHz if needed
    if sr != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SAMPLE_RATE)
        waveform = resampler(waveform)

    return waveform


def _run_inference(audio: torch.Tensor) -> dict:
    """Windowed inference on a waveform tensor. Returns spoof probability + verdict."""
    # Guard against digital silence / zero audio
    rms = float(torch.sqrt(torch.mean(audio.float()**2)))
    if rms < 0.003:
        return {
            "spoof_probability": 0.0,
            "peak_spoof_confidence": 0.0,
            "verdict": "SILENCE",
            "windows_analyzed": 0,
        }

    # Pad if under 1 second
    if len(audio) < TARGET_SAMPLE_RATE:
        padding = TARGET_SAMPLE_RATE - len(audio)
        audio = torch.nn.functional.pad(audio, (0, padding))

    # Slice into 3-second windows with 1.5 s step
    chunks = []
    if len(audio) <= WINDOW_SAMPLES:
        chunks.append(audio)
    else:
        step = int(TARGET_SAMPLE_RATE * 1.5)
        for start in range(0, len(audio) - WINDOW_SAMPLES + 1, step):
            chunks.append(audio[start : start + WINDOW_SAMPLES])

    # Batched feature extraction
    batch_raw = [c.numpy() for c in chunks]
    inputs = feature_extractor(
        batch_raw,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    input_values = inputs["input_values"].to(DEVICE)
    if DEVICE.type == "cuda":
        input_values = input_values.half()

    with torch.inference_mode():
        logits = model(input_values=input_values).logits
        probs = torch.softmax(logits, dim=-1)
        # Class 1 = Spoof/Cloned, Class 0 = Real
        fake_scores = probs[:, 1].tolist()

    avg_fake_prob = float(np.mean(fake_scores))
    max_fake_prob = float(np.max(fake_scores))

    return {
        "spoof_probability": round(avg_fake_prob, 4),
        "peak_spoof_confidence": round(max_fake_prob, 4),
        "verdict": "FAKE" if avg_fake_prob > 0.60 else "REAL",
        "windows_analyzed": len(chunks),
    }


# ──────────────────────────────────────────────
# Endpoint 1: File upload (original)
# ──────────────────────────────────────────────
@app.post("/detect")
async def detect_voice(file: UploadFile = File(...)):
    try:
        content = await file.read()
        audio = prepare_audio(content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid audio format: {e}")

    result = _run_inference(audio)
    if DEVICE.type == "cuda":
        result["device"] = torch.cuda.get_device_name(0)
    else:
        result["device"] = "cpu"
    return result


# ──────────────────────────────────────────────
# Endpoint 2: Raw bytes (server-to-server)
# Main server POSTs raw PCM / WAV bytes here
# ──────────────────────────────────────────────
@app.post("/detect-chunk")
async def detect_chunk(request: Request):
    body = await request.body()
    if not body or len(body) < 2:
        raise HTTPException(status_code=400, detail="Empty or too-short audio payload")

    try:
        audio = prepare_audio(body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Audio decode error: {e}")

    result = _run_inference(audio)
    return {
        "spoof_probability": result["spoof_probability"],
        "verdict": result["verdict"],
    }


# ──────────────────────────────────────────────
# Health / GPU status
# ──────────────────────────────────────────────
@app.get("/health")
def health_check():
    info = {"status": "ready", "device": str(DEVICE)}
    if DEVICE.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


@app.get("/gpu-status")
def gpu_status():
    if DEVICE.type != "cuda":
        return {"device": "cpu", "message": "Running on CPU, no VRAM stats"}
    allocated = torch.cuda.memory_allocated(DEVICE) / (1024 ** 2)
    reserved = torch.cuda.memory_reserved(DEVICE) / (1024 ** 2)
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_allocated_mb": round(allocated, 2),
        "vram_reserved_mb": round(reserved, 2),
    }