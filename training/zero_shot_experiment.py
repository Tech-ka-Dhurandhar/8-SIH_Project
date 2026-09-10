"""
Zero-Shot Classification Experiment (Phase 1)
Uses facebook/bart-large-mnli for zero-shot intent classification of scam phrases.
This was an early experiment before the fine-tuned DistilBERT model was trained.
"""

import torch
from transformers import pipeline

# 1. Check if GPU is available
device = 0 if torch.cuda.is_available() else -1
print(f"Running on: {'NVIDIA GPU (CUDA)' if device == 0 else 'CPU'}")

# 2. Load the zero-shot classification pipeline
print("Loading model weights... (this may take a minute on first run)")
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=device
)

# 3. Define the psychological tactics you want to catch
CANDIDATE_LABELS = [
    "urgent deadline or emergency pressure",
    "police or authority legal threat",
    "instruction to keep call secret or not hang up",
    "demanding otp password or bank transfer",
    "normal safe conversation"
]

# 4. Test sentences (mix of scam phrases and normal conversation)
test_phrases = [
    "This is Officer Sharma from Crime Branch, do not disconnect the call.",
    "Your bank account is blocked. Send the 6-digit code within two minutes.",
    "Hey bro, did you submit the history assignment yet?",
    "Keep this strictly between us, do not tell your parents or bank manager.",
    "Can you pick up some milk on your way back home?"
]

# 5. Run inference and inspect the scores
print("\n--- TEST RESULTS ---")
for phrase in test_phrases:
    result = classifier(phrase, candidate_labels=CANDIDATE_LABELS, multi_label=True)
    print(f"\nSentence: \"{phrase}\"")
    for label, score in zip(result['labels'], result['scores']):
        if score > 0.01:  # Only print scores that cross a relevance threshold
            print(f"  -> {label}: {score:.2f}")
