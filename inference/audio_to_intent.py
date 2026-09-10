import os
import torch
import numpy as np
from pathlib import Path
from faster_whisper import WhisperModel
from transformers import pipeline

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "scam_detector"
AUDIO_DIR = BASE_DIR / "data" / "audio"

# 1. Device Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running pipeline on: {device}")

# 2. Load optimized Whisper model
# "large-v3-turbo" gives near state-of-the-art accuracy on Indian accents and Hindi
# and uses under 2 GB VRAM on your RTX 4050.
# (If download speed is slow, you can change "large-v3-turbo" to "small")
MODEL_SIZE = "large-v3-turbo"
print(f"Loading faster-whisper ({MODEL_SIZE})...")
whisper_model = WhisperModel(MODEL_SIZE, device=device, compute_type="float16")

# 3. Load your fine-tuned scam classifier
print("Loading fine-tuned scam detector...")
classifier = pipeline(
    "text-classification",
    model=str(MODEL_DIR),
    device=0 if device == "cuda" else -1
)

# 4. Processing Pipeline
def process_audio_file(audio_path: str):
    print(f"\nProcessing audio: {audio_path}")
    
    # Prompt priming steers Whisper toward domain-specific terms and Indian call vocabulary
    context_prompt = (
        "Indian caller discussing police, CBI, crime branch, customs parcel, "
        "Aadhaar card, PAN card, bank account freeze, OTP, fine, and urgent payment."
    )
    
    segments, info = whisper_model.transcribe(
        audio_path,
        task="translate",                        # Direct translation to fluent English
        beam_size=3,                             # Explores top paths; stops hallucination loops
        best_of=3,
        temperature=0.0,                         # Deterministic output; prevents creative rambling
        vad_filter=True,                         # Strips silence and background hiss
        vad_parameters=dict(min_silence_duration_ms=500),
        initial_prompt=context_prompt
    )
    
    transcription = " ".join([segment.text for segment in segments]).strip()
    
    if not transcription:
        return {
            "detected_language": info.language,
            "transcript": "",
            "verdict": "SILENCE_OR_EMPTY",
            "confidence": 0.0
        }
    
    # Run the translated English text through your fine-tuned DistilBERT model
    prediction = classifier(transcription)[0]
    
    return {
        "detected_language": info.language,
        "language_confidence": round(info.language_probability, 2),
        "english_transcript": transcription,
        "verdict": prediction["label"],
        "confidence": round(prediction["score"], 4)
    }

# 5. Execution Test
if __name__ == "__main__":
    test_audio = str(AUDIO_DIR / "test_audio.wav")
    
    if os.path.exists(test_audio):
        result = process_audio_file(test_audio)
        print("\n" + "="*40)
        print("PIPELINE RESULT")
        print("="*40)
        print(f"Detected Language:    {result['detected_language']} ({result.get('language_confidence', 0)*100:.0f}%)")
        print(f"Translated Text:      \"{result.get('english_transcript', result.get('transcript', ''))}\"")
        print(f"Scam Verdict:         {result['verdict']} ({result['confidence'] * 100:.2f}%)")
    else:
        print(f"\nCould not find '{test_audio}'. Drop a WAV audio recording into data/audio/ to run.")
