import torch
from pathlib import Path
from transformers import pipeline

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "scam_detector"

# Load directly from the saved local model
detector = pipeline(
    "text-classification",
    model=str(MODEL_DIR),
    device=0 if torch.cuda.is_available() else -1
)

samples = [
    "Your electricity will be cut off in 10 minutes unless you pay the fine immediately.",
    "Hey, are you free to grab coffee this afternoon?",
    "This is Officer Sharma from the CBI. A warrant has been issued against your Aadhaar card.",
    "Please send the project summary slide deck whenever you get time."
]

print("\n--- Model Predictions ---")
for text in samples:
    pred = detector(text)[0]
    print(f"\nText: \"{text}\"")
    print(f"Verdict: {pred['label']} (Confidence: {pred['score']:.2%})")
