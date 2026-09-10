"""
test_custom.py -- Universal Evaluation Benchmark for Any Custom Audio Dataset
==============================================================================

A flexible test script for testing the WavLM Deepfake Detector on any custom
audio dataset.

Supported Modes:
----------------
1. Subfolder Mode (Default):
   Place your files into 'real/' and 'fake/' subdirectories:
       my_dataset/
       |-- real/   (human / genuine audio)
       `-- fake/   (synthetic / cloned audio)

   Run:
       python test_custom.py --dir path/to/my_dataset

2. Separate Directories:
   Specify distinct folders for real and fake files:
       python test_custom.py --real-dir path/to/real --fake-dir path/to/fake

3. CSV / Metadata File:
   A CSV mapping audio files to labels (columns: filename/filepath, label):
       python test_custom.py --dir path/to/audio --labels metadata.csv

4. Uniform Label Mode:
   When all files in a folder share the same ground truth:
       python test_custom.py --dir path/to/audio --all-real
       python test_custom.py --dir path/to/audio --all-fake

5. Unlabeled / Discovery Mode:
   Run predictions on any folder without known labels:
       python test_custom.py --dir path/to/audio

6. In-Process GPU Mode (No server needed!):
   Evaluate directly in the script without starting Uvicorn:
       python test_custom.py --dir path/to/my_dataset --in-process

7. Threshold Calibration:
   Test custom decision boundaries (default 0.60):
       python test_custom.py --dir path/to/my_dataset --threshold 0.75

Output:
-------
• Prints detailed per-file results with confidence and latency.
• Computes Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
• Lists false positives and false negatives for error analysis.
• Exports complete results to CSV (--csv results.csv).
"""

import os
import sys
import csv
import time
import argparse
import requests
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

# Ensure safe console output across all Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mp4"}

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"


# ------------------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------------------

@dataclass
class SampleResult:
    filepath: str
    rel_path: str
    ground_truth: str        # "REAL", "FAKE", or "UNKNOWN"
    predicted: str           # "REAL" or "FAKE"
    avg_confidence: float    # Average spoof score
    peak_confidence: float   # Max spoof score across chunks
    windows: int
    correct: bool | None     # None if ground_truth is UNKNOWN
    duration_ms: float


@dataclass
class MetricsBucket:
    name: str
    tp: int = 0   # True Positive  (FAKE correctly detected)
    tn: int = 0   # True Negative  (REAL correctly identified)
    fp: int = 0   # False Positive (REAL wrongly called FAKE)
    fn: int = 0   # False Negative (FAKE wrongly called REAL)
    total: int = 0

    def add(self, ground_truth: str, predicted: str):
        if ground_truth not in ("REAL", "FAKE"):
            return
        self.total += 1
        if ground_truth == "FAKE" and predicted == "FAKE":
            self.tp += 1
        elif ground_truth == "REAL" and predicted == "REAL":
            self.tn += 1
        elif ground_truth == "REAL" and predicted == "FAKE":
            self.fp += 1
        elif ground_truth == "FAKE" and predicted == "REAL":
            self.fn += 1

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def real_accuracy(self) -> float:
        total_real = self.tn + self.fp
        return self.tn / total_real if total_real else 0.0

    @property
    def fake_accuracy(self) -> float:
        total_fake = self.tp + self.fn
        return self.tp / total_fake if total_fake else 0.0


# ------------------------------------------------------------------------------
# Sample Discovery Logic
# ------------------------------------------------------------------------------

def normalize_label(val: str) -> str:
    v = str(val).strip().lower()
    if v in ("real", "human", "genuine", "bonafide", "original", "0", "false", "legit"):
        return "REAL"
    elif v in ("fake", "synthetic", "spoof", "cloned", "deepfake", "1", "true"):
        return "FAKE"
    return "UNKNOWN"


def discover_from_csv(dataset_dir: Path, csv_path: Path) -> list[dict]:
    samples = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.lower() for c in (reader.fieldnames or [])]
        
        file_col = next((c for c in reader.fieldnames if c.lower() in ("filename", "file", "filepath", "path", "audio", "audio_path")), None)
        label_col = next((c for c in reader.fieldnames if c.lower() in ("label", "target", "ground_truth", "truth", "verdict", "class")), None)

        if not file_col:
            raise ValueError(f"Could not find a file column in {csv_path}. (Looked for: filename, filepath, path, audio)")

        for row in reader:
            fname = row[file_col].strip()
            fpath = dataset_dir / fname
            if not fpath.is_file():
                # Try finding just by basename
                matches = list(dataset_dir.rglob(Path(fname).name))
                if matches:
                    fpath = matches[0]
                else:
                    continue

            gt = normalize_label(row[label_col]) if label_col and label_col in row else "UNKNOWN"
            samples.append({
                "filepath": str(fpath.resolve()),
                "rel_path": str(fpath.relative_to(dataset_dir)),
                "ground_truth": gt,
            })
    return samples


def discover_from_dirs(dataset_dir: Path, real_dir: Path | None = None, fake_dir: Path | None = None, uniform_gt: str | None = None) -> list[dict]:
    samples = []

    # Case A: Explicit real_dir and fake_dir
    if real_dir or fake_dir:
        if real_dir and real_dir.is_dir():
            for f in real_dir.rglob("*"):
                if f.suffix.lower() in AUDIO_EXTENSIONS:
                    samples.append({"filepath": str(f.resolve()), "rel_path": str(f.name), "ground_truth": "REAL"})
        if fake_dir and fake_dir.is_dir():
            for f in fake_dir.rglob("*"):
                if f.suffix.lower() in AUDIO_EXTENSIONS:
                    samples.append({"filepath": str(f.resolve()), "rel_path": str(f.name), "ground_truth": "FAKE"})
        return samples

    # Case B: Uniform ground truth specified (--all-real / --all-fake)
    if uniform_gt in ("REAL", "FAKE"):
        for f in dataset_dir.rglob("*"):
            if f.suffix.lower() in AUDIO_EXTENSIONS:
                samples.append({
                    "filepath": str(f.resolve()),
                    "rel_path": str(f.relative_to(dataset_dir)),
                    "ground_truth": uniform_gt,
                })
        return samples

    # Case C: Subdirectory / Pattern heuristic
    for f in dataset_dir.rglob("*"):
        if f.suffix.lower() not in AUDIO_EXTENSIONS:
            continue

        parts = [p.lower() for p in f.parts]
        stem = f.stem.lower()

        # Check folder names
        if any(p in ("real", "human", "genuine", "bonafide", "original") for p in parts[:-1]):
            gt = "REAL"
        elif any(p in ("fake", "synthetic", "spoof", "cloned", "deepfake") for p in parts[:-1]):
            gt = "FAKE"
        # Check filename stem
        elif any(k in stem for k in ("real", "human", "genuine", "original", "orig")) or stem.startswith("o1") or stem.startswith("o2") or stem.startswith("o_"):
            gt = "REAL"
        elif any(k in stem for k in ("fake", "synthetic", "synth", "syn", "spoof", "cloned")):
            gt = "FAKE"
        else:
            gt = "UNKNOWN"

        samples.append({
            "filepath": str(f.resolve()),
            "rel_path": str(f.relative_to(dataset_dir)),
            "ground_truth": gt,
        })

    return samples


# ------------------------------------------------------------------------------
# Inference Execution (HTTP Client or In-Process)
# ------------------------------------------------------------------------------

def run_http_inference(filepath: str, base_url: str) -> dict:
    url = base_url.rstrip("/") + "/detect"
    filename = os.path.basename(filepath)
    ext = os.path.splitext(filename)[1].lower()

    mime_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
    }
    mime = mime_map.get(ext, "application/octet-stream")

    with open(filepath, "rb") as f:
        t0 = time.perf_counter()
        resp = requests.post(url, files={"file": (filename, f, mime)})
        elapsed_ms = (time.perf_counter() - t0) * 1000

    resp.raise_for_status()
    data = resp.json()
    data["_elapsed_ms"] = elapsed_ms
    return data


class InProcessDetector:
    """Direct GPU inference without requiring a separate HTTP server."""
    def __init__(self):
        print(f"\n{CYAN}Initializing in-process WavLM detector directly on GPU...{RESET}")
        import WavLM
        self.prepare_audio = WavLM.prepare_audio
        self.feature_extractor = WavLM.feature_extractor
        self.model = WavLM.model
        self.device = WavLM.DEVICE
        self.target_sample_rate = WavLM.TARGET_SAMPLE_RATE
        self.window_samples = WavLM.WINDOW_SAMPLES
        import torch
        import numpy as np
        self.torch = torch
        self.np = np

    def predict(self, filepath: str, threshold: float = 0.60) -> dict:
        t0 = time.perf_counter()
        with open(filepath, "rb") as f:
            content = f.read()

        audio = self.prepare_audio(content)

        # Pad if under 1 second
        if len(audio) < self.target_sample_rate:
            padding = self.target_sample_rate - len(audio)
            audio = self.torch.nn.functional.pad(audio, (0, padding))

        # Slice into 3s windows with 1.5s step
        chunks = []
        if len(audio) <= self.window_samples:
            chunks.append(audio)
        else:
            step = int(self.target_sample_rate * 1.5)
            for start in range(0, len(audio) - self.window_samples + 1, step):
                chunks.append(audio[start : start + self.window_samples])

        batch_raw = [c.numpy() for c in chunks]
        inputs = self.feature_extractor(
            batch_raw,
            sampling_rate=self.target_sample_rate,
            return_tensors="pt",
            padding=True,
        )

        input_values = inputs["input_values"].to(self.device).half()

        with self.torch.inference_mode():
            logits = self.model(input_values=input_values).logits
            probs = self.torch.softmax(logits, dim=-1)
            fake_scores = probs[:, 1].tolist()

        avg_fake_prob = float(self.np.mean(fake_scores))
        max_fake_prob = float(self.np.max(fake_scores))
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            "verdict": "FAKE" if avg_fake_prob > threshold else "REAL",
            "average_spoof_confidence": round(avg_fake_prob, 4),
            "peak_spoof_confidence": round(max_fake_prob, 4),
            "windows_analyzed": len(chunks),
            "_elapsed_ms": elapsed_ms,
        }


# ------------------------------------------------------------------------------
# Formatting & Reports
# ------------------------------------------------------------------------------

def color_pct(value: float, good_thresh=0.80, warn_thresh=0.60) -> str:
    pct = f"{value * 100:.1f}%"
    if value >= good_thresh:
        return f"{GREEN}{pct}{RESET}"
    elif value >= warn_thresh:
        return f"{YELLOW}{pct}{RESET}"
    else:
        return f"{RED}{pct}{RESET}"


def print_header(title: str):
    width = 90
    print(f"\n{BOLD}{'=' * width}{RESET}")
    print(f"{BOLD}{title.center(width)}{RESET}")
    print(f"{BOLD}{'=' * width}{RESET}")


def print_metrics_table(buckets: list[MetricsBucket], title: str):
    print(f"\n{CYAN}{BOLD}> {title}{RESET}")
    header = f"  {'Category':<22} {'Total':>6}  {'Accuracy':>10}  {'Prec(F)':>9}  {'Rec(F)':>9}  {'F1(F)':>8}  {'Real Acc':>10}  {'Fake Acc':>10}"
    print(f"{DIM}{header}{RESET}")
    print(f"  {'-' * 95}")

    for b in buckets:
        print(
            f"  {b.name:<22} {b.total:>6}  "
            f"{color_pct(b.accuracy):>19}  "
            f"{color_pct(b.precision):>18}  "
            f"{color_pct(b.recall):>18}  "
            f"{color_pct(b.f1):>17}  "
            f"{color_pct(b.real_accuracy):>19}  "
            f"{color_pct(b.fake_accuracy):>19}"
        )


def print_confusion_matrix(b: MetricsBucket):
    print(f"\n{CYAN}{BOLD}> Confusion Matrix{RESET}")
    print(f"                    Predicted REAL    Predicted FAKE")
    print(f"  Actual REAL       {GREEN}{b.tn:>8}{RESET} (TN)     {RED}{b.fp:>8}{RESET} (FP)")
    print(f"  Actual FAKE       {RED}{b.fn:>8}{RESET} (FN)     {GREEN}{b.tp:>8}{RESET} (TP)")


def print_failures(results: list[SampleResult]):
    failures = [r for r in results if r.correct is False]
    if not failures:
        print(f"\n  {GREEN}* 0 errors recorded!{RESET}")
        return

    print(f"\n{CYAN}{BOLD}> Misclassified Samples ({len(failures)} errors){RESET}")
    print(f"  {'Sample Path':<48} {'Truth':>6}  {'Predicted':>9}  {'Confidence':>12}  {'Type':<15}")
    print(f"  {'-' * 95}")

    for r in failures:
        truth_col = GREEN if r.ground_truth == "REAL" else RED
        pred_col = RED if r.predicted == "FAKE" else YELLOW
        err_type = "False Positive" if r.ground_truth == "REAL" else "False Negative"
        print(
            f"  {r.rel_path:<48} "
            f"{truth_col}{r.ground_truth:>6}{RESET}  "
            f"{pred_col}{r.predicted:>9}{RESET}  "
            f"{r.avg_confidence:>12.4f}  "
            f"{DIM}{err_type:<15}{RESET}"
        )


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Universal evaluation benchmark for any custom audio dataset using WavLM."
    )
    parser.add_argument(
        "--dir",
        default=".",
        help="Path to the custom dataset root directory (default: current directory)",
    )
    parser.add_argument(
        "--real-dir",
        default=None,
        help="Explicit directory containing genuine/human audio samples.",
    )
    parser.add_argument(
        "--fake-dir",
        default=None,
        help="Explicit directory containing synthetic/cloned audio samples.",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Path to a CSV file containing filenames and labels (REAL / FAKE).",
    )
    parser.add_argument(
        "--all-real",
        action="store_true",
        help="Treat ALL files in the dataset as ground-truth REAL human voices.",
    )
    parser.add_argument(
        "--all-fake",
        action="store_true",
        help="Treat ALL files in the dataset as ground-truth FAKE synthetic voices.",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of running WavLM FastAPI service (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run inference directly on GPU in this process without needing Uvicorn server.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Decision boundary for FAKE verdict (default: 0.60).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of samples to process.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to export per-file evaluation results as CSV.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dir).resolve()
    if not dataset_path.is_dir() and not (args.real_dir or args.fake_dir):
        print(f"{RED}ERROR: Dataset directory not found: {dataset_path}{RESET}")
        sys.exit(1)

    # 1. Discover Samples
    uniform_gt = "REAL" if args.all_real else ("FAKE" if args.all_fake else None)
    if args.labels:
        csv_file = Path(args.labels).resolve()
        if not csv_file.is_file():
            print(f"{RED}ERROR: Labels CSV file not found: {csv_file}{RESET}")
            sys.exit(1)
        samples = discover_from_csv(dataset_path, csv_file)
    else:
        real_p = Path(args.real_dir).resolve() if args.real_dir else None
        fake_p = Path(args.fake_dir).resolve() if args.fake_dir else None
        samples = discover_from_dirs(dataset_path, real_p, fake_p, uniform_gt)

    if args.limit:
        samples = samples[:args.limit]

    if not samples:
        print(f"{RED}No audio files found in {dataset_path}.{RESET}")
        sys.exit(1)

    num_real = sum(1 for s in samples if s["ground_truth"] == "REAL")
    num_fake = sum(1 for s in samples if s["ground_truth"] == "FAKE")
    num_unk  = sum(1 for s in samples if s["ground_truth"] == "UNKNOWN")
    has_labels = (num_real + num_fake) > 0

    print_header("WavLM Custom Dataset Evaluation Benchmark")
    print(f"  Dataset    : {dataset_path}")
    print(f"  Mode       : {'In-Process Direct GPU' if args.in_process else f'HTTP API ({args.url})'}")
    print(f"  Samples    : {len(samples)} total ({num_real} REAL / {num_fake} FAKE / {num_unk} UNLABELED)")
    print(f"  Threshold  : {args.threshold}")

    # 2. Setup Inference
    detector = InProcessDetector() if args.in_process else None

    # 3. Run Inference
    results: list[SampleResult] = []
    total = len(samples)

    print(f"\n{BOLD}Running inference...{RESET}\n")

    for i, s in enumerate(samples, 1):
        gt = s["ground_truth"]
        gt_tag = f"{GREEN}REAL{RESET}" if gt == "REAL" else (f"{RED}FAKE{RESET}" if gt == "FAKE" else f"{DIM}UNLABELED{RESET}")
        print(f"  [{i:>4}/{total}] {s['rel_path'][:45]:<45} ({gt_tag})", end="  ", flush=True)

        try:
            if detector:
                resp = detector.predict(s["filepath"], threshold=args.threshold)
            else:
                resp = run_http_inference(s["filepath"], args.url)
        except requests.exceptions.ConnectionError:
            print(f"\n{RED}ERROR: Could not connect to {args.url}. Is the WavLM server running?{RESET}")
            print(f"{YELLOW}Tip: You can pass --in-process to run directly without starting the server!{RESET}")
            sys.exit(1)
        except Exception as e:
            print(f"{RED}FAIL ({e}){RESET}")
            continue

        pred = resp["verdict"]
        # Apply custom threshold if specified
        if args.threshold != 0.60 and not detector:
            pred = "FAKE" if resp["average_spoof_confidence"] > args.threshold else "REAL"

        correct = (pred == gt) if gt in ("REAL", "FAKE") else None
        result = SampleResult(
            filepath=s["filepath"],
            rel_path=s["rel_path"],
            ground_truth=gt,
            predicted=pred,
            avg_confidence=resp["average_spoof_confidence"],
            peak_confidence=resp["peak_spoof_confidence"],
            windows=resp["windows_analyzed"],
            correct=correct,
            duration_ms=resp.get("_elapsed_ms", 0),
        )
        results.append(result)

        if correct is True:
            flag = f"{GREEN}PASS{RESET}"
        elif correct is False:
            flag = f"{RED}FAIL{RESET}"
        else:
            flag = f"{CYAN}EVAL{RESET}"

        print(f"-> {pred:<4}  conf={result.avg_confidence:.4f}  {flag}  ({result.duration_ms:.0f}ms)")

    if not results:
        print(f"{RED}No predictions collected.{RESET}")
        sys.exit(1)

    # 4. Compute Metrics
    overall = MetricsBucket("Overall")
    by_format = defaultdict(lambda: MetricsBucket(""))
    pred_real = sum(1 for r in results if r.predicted == "REAL")
    pred_fake = sum(1 for r in results if r.predicted == "FAKE")

    for r in results:
        overall.add(r.ground_truth, r.predicted)
        ext = os.path.splitext(r.filepath)[1].lower()
        by_format[ext].name = ext
        by_format[ext].add(r.ground_truth, r.predicted)

    # 5. Output Reports
    print_header("RESULTS")
    if has_labels:
        print_metrics_table([overall], "Overall Performance")
        print_confusion_matrix(overall)
        print_metrics_table(sorted(by_format.values(), key=lambda b: b.name), "By Audio Format")
        print_header("ERROR & FAILURE ANALYSIS")
        print_failures(results)
    else:
        print(f"\n{CYAN}{BOLD}> Summary of Predictions (Unlabeled Dataset){RESET}")
        print(f"  Total Processed    : {len(results)}")
        print(f"  Predicted as REAL  : {GREEN}{pred_real}{RESET} ({pred_real/len(results)*100:.1f}%)")
        print(f"  Predicted as FAKE  : {RED}{pred_fake}{RESET} ({pred_fake/len(results)*100:.1f}%)")

    # Latency Stats
    lats = [r.duration_ms for r in results]
    print(f"\n{CYAN}{BOLD}> Latency{RESET}")
    print(f"  Mean : {sum(lats) / len(lats):.1f} ms")
    print(f"  Min  : {min(lats):.1f} ms")
    print(f"  Max  : {max(lats):.1f} ms")

    # CSV Export
    if args.csv:
        csv_path = Path(args.csv)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "rel_path", "filepath", "format", "ground_truth", "predicted",
                "correct", "avg_spoof_confidence", "peak_spoof_confidence",
                "windows_analyzed", "latency_ms"
            ])
            for r in results:
                writer.writerow([
                    r.rel_path, r.filepath, os.path.splitext(r.filepath)[1].lower(),
                    r.ground_truth, r.predicted, r.correct,
                    f"{r.avg_confidence:.4f}", f"{r.peak_confidence:.4f}",
                    r.windows, f"{r.duration_ms:.1f}"
                ])
        print(f"\n  {GREEN}Results saved to {csv_path.resolve()}{RESET}")

    # Final Summary
    if has_labels:
        print_header("SUMMARY")
        acc = overall.accuracy
        print(f"  Overall Accuracy : {color_pct(acc)}")
        if overall.tn + overall.fp > 0:
            print(f"  REAL Accuracy    : {color_pct(overall.real_accuracy)}  ({overall.tn}/{overall.tn + overall.fp} human voices identified)")
        if overall.tp + overall.fn > 0:
            print(f"  FAKE Accuracy    : {color_pct(overall.fake_accuracy)}  ({overall.tp}/{overall.tp + overall.fn} synthetics detected)")
        print(f"  Precision (FAKE) : {color_pct(overall.precision)}")
        print(f"  Recall (FAKE)    : {color_pct(overall.recall)}")
        print(f"  F1-Score (FAKE)  : {color_pct(overall.f1)}")
        print()


if __name__ == "__main__":
    main()
