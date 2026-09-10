import torch
import pandas as pd
import numpy as np
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "scam_detector"
TEST_FILE = BASE_DIR / "data" / "processed" / "clean_test.csv"

# 1. Check GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running evaluation on: {device}")

# 2. Load the saved model and tokenizer
print(f"Loading model from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH)).to(device)

# 3. Load the test data
print(f"Loading test data from {TEST_FILE}...")
df_test = pd.read_csv(TEST_FILE)

# Ensure text rows are strings and labels are integers
df_test["text"] = df_test["text"].astype(str)
df_test["label"] = df_test["label"].astype(int)

test_dataset = Dataset.from_pandas(df_test)

# 4. Tokenize the test data
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

print("Tokenizing test samples...")
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# 5. Run inference with Hugging Face Trainer
trainer = Trainer(model=model)
print("Running predictions on the test set...")
predictions_output = trainer.predict(tokenized_test)

# Convert logits to class predictions (0 or 1)
y_preds = np.argmax(predictions_output.predictions, axis=-1)
y_true = df_test["label"].values

# 6. Calculate and display evaluation metrics
acc = accuracy_score(y_true, y_preds)
print("\n" + "="*40)
print(f"OVERALL ACCURACY: {acc * 100:.2f}%")
print("="*40)

print("\n--- Detailed Classification Report ---")
target_names = ["LEGIT (0)", "SCAM (1)"]
print(classification_report(y_true, y_preds, target_names=target_names, digits=4))

print("--- Confusion Matrix ---")
cm = confusion_matrix(y_true, y_preds)
print(f"True Legit correctly flagged as Legit: {cm[0][0]}")
print(f"Legit falsely flagged as Scam (False Positives): {cm[0][1]}")
print(f"Scam missed and flagged as Legit (False Negatives): {cm[1][0]}")
print(f"True Scam correctly flagged as Scam: {cm[1][1]}")
