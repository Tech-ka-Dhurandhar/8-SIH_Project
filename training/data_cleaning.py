import pandas as pd
from pathlib import Path

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# 1. Load the raw Kaggle files
print("Reading raw CSV files...")
train_df = pd.read_csv(RAW_DIR / "composite_train.csv")
test_df = pd.read_csv(RAW_DIR / "composite_test.csv")

print(f"Initial raw training rows: {len(train_df)}")
print(f"Initial raw test rows: {len(test_df)}")

# 2. Clean: Remove missing text and exact duplicate transcripts
# Dropping duplicates prevents the model from memorizing identical repetitive scripts
train_clean = train_df.dropna(subset=['text', 'label']).drop_duplicates(subset=['text']).copy()
test_clean = test_df.dropna(subset=['text', 'label']).drop_duplicates(subset=['text']).copy()

# Ensure label is clean integer (0 or 1)
train_clean['label'] = train_clean['label'].astype(int)
test_clean['label'] = test_clean['label'].astype(int)

# 3. Balance the Training Set
# For a quick prototype, 3,000 scam + 3,000 legit rows gives high accuracy and trains in ~5 mins
num_samples_per_class = min(
    len(train_clean[train_clean['label'] == 1]),
    len(train_clean[train_clean['label'] == 0]),
    3000
)

scam_train = train_clean[train_clean['label'] == 1].sample(n=num_samples_per_class, random_state=42)
legit_train = train_clean[train_clean['label'] == 0].sample(n=num_samples_per_class, random_state=42)

# Combine and shuffle
balanced_train = pd.concat([scam_train, legit_train]).sample(frac=1.0, random_state=42).reset_index(drop=True)

# 4. Prepare a Test Set (for checking performance after training)
test_sample_size = min(len(test_clean), 1000)
sample_test = test_clean.sample(n=test_sample_size, random_state=42).reset_index(drop=True)

# 5. Save the ready files
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

train_out = PROCESSED_DIR / "clean_train.csv"
test_out = PROCESSED_DIR / "clean_test.csv"

balanced_train.to_csv(train_out, index=False)
sample_test.to_csv(test_out, index=False)

print("\n--- Data Preparation Complete ---")
print(f"Saved '{train_out}' with {len(balanced_train)} rows.")
print(f"  - Scam samples (1): {(balanced_train['label'] == 1).sum()}")
print(f"  - Legit samples (0): {(balanced_train['label'] == 0).sum()}")
print(f"Saved '{test_out}' with {len(sample_test)} rows.")
