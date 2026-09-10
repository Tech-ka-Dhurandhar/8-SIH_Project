# Vishing Detection Engine (SIH Project)

Real-time vishing (voice phishing) detection system built for **Smart India Hackathon**. It combines Whisper-based speech transcription with a fine-tuned DistilBERT scam classifier to detect fraudulent phone calls in real time.

## Project Structure

```
SIH_Project/
├── data/
│   ├── raw/                    # Raw Kaggle datasets
│   │   ├── composite_train.csv
│   │   └── composite_test.csv
│   ├── processed/              # Cleaned & balanced datasets
│   │   ├── clean_train.csv
│   │   └── clean_test.csv
│   └── audio/                  # Test audio files
│       └── test_audio.wav
├── models/
│   └── scam_detector/          # Fine-tuned DistilBERT model
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── training/                   # Model training & evaluation scripts
│   ├── data_cleaning.py        # Prepare raw data → balanced CSV
│   ├── train_model.py          # Fine-tune DistilBERT on scam data
│   ├── evaluate.py             # Evaluate model on test set
│   ├── zero_shot_experiment.py # Early zero-shot experiment (Phase 1)
│   └── results/                # Training checkpoints
├── inference/                  # Standalone inference scripts
│   ├── audio_to_intent.py      # Full pipeline: audio → transcript → verdict
│   └── test_inferences.py      # Quick text-only model test
├── server.py                   # FastAPI WebSocket server
├── run_server.bat              # Windows launcher script
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch transformers faster-whisper fastapi uvicorn soundfile numpy pandas datasets evaluate scikit-learn
```

### 2. Start the Server

```bash
run_server.bat
# or manually:
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

The WebSocket endpoint is at `ws://localhost:8000/ws/stream`. Health check at `GET /health`.

### 3. Run Inference (Standalone)

```bash
# Full audio pipeline
python inference/audio_to_intent.py

# Quick text-only test
python inference/test_inferences.py
```

## Training Pipeline

```bash
# Step 1: Clean and balance raw data
python training/data_cleaning.py

# Step 2: Fine-tune DistilBERT
python training/train_model.py

# Step 3: Evaluate on test set
python training/evaluate.py
```

## How It Works

1. **Audio Input** → Received via WebSocket as 16kHz mono WAV chunks
2. **Whisper Transcription** → `large-v3-turbo` translates any language to English in ~60-80ms
3. **Sliding Context Window** → Maintains last 4 utterances for context-aware classification
4. **Scam Detection** → Fine-tuned DistilBERT classifies the rolling context as SCAM/LEGIT
5. **Threat Score Latching** → Score ratchets up on scam signals, decays 5% per benign turn
6. **Real-Time Alert** → Returns ALERT when threat score crosses 0.85 threshold
