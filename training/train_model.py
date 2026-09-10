import os
import torch
import numpy as np
import evaluate
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_OUTPUT_DIR = BASE_DIR / "models" / "scam_detector"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# 1. Verify GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# 2. Load the cleaned datasets
print("\nLoading CSV datasets...")
dataset = load_dataset("csv", data_files={
    "train": str(DATA_DIR / "clean_train.csv"),
    "test": str(DATA_DIR / "clean_test.csv")
})

# 3. Load Tokenizer
MODEL_NAME = "distilbert-base-uncased"
print(f"Loading tokenizer for {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    # Truncate to 128 tokens; phone dialogue segments are short and fast
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

print("Tokenizing datasets...")
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 4. Define Evaluation Metrics
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=predictions, references=labels)["f1"]
    return {"accuracy": acc, "f1": f1}

# 5. Load Model Architecture
print("Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, 
    num_labels=2,
    id2label={0: "LEGIT", 1: "SCAM"},
    label2id={"LEGIT": 0, "SCAM": 1}
)

# 6. Training Configuration (Tuned for RTX 4050 6GB)
training_args = TrainingArguments(
    output_dir=str(RESULTS_DIR),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    fp16=True,                       # Fast FP16 execution on CUDA
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1"
)

# 7. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

# 8. Train
print("\n--- Starting Training ---")
trainer.train()

# 9. Save the Final Model Locally
print(f"\nSaving fine-tuned model to {MODEL_OUTPUT_DIR}...")
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(MODEL_OUTPUT_DIR))
tokenizer.save_pretrained(str(MODEL_OUTPUT_DIR))
print("Model saved successfully!")
