"""
test_file.py — Evaluation Benchmark for WavLM Deepfake Detector
================================================================

Runs the WavLM model against the Indian_Languages_Audio_Dataset/ and
measures how accurately it classifies real human speech as REAL.

    DataSet/
    └── Indian_Languages_Audio_Dataset/
        ├── Bengali/   (1000 mp3 files — all real human speech)
        ├── Gujarati/
        ├── Hindi/
        ├── Kannada/
        ├── Malayalam/
        ├── Marathi/
        ├── Punjabi/
        ├── Tamil/
        ├── Telugu/
        └── Urdu/

All audio files are genuine human recordings. The test checks whether
the WavLM deepfake detector correctly labels them as REAL (true negatives)
and flags any false positives (real speech wrongly called FAKE).

Usage
-----
    # Run against the live FastAPI server (default http://localhost:8000):
    python test_file.py

    # Point at a different host:
    python test_file.py --url http://192.168.1.10:8000

    # Export per-file results to CSV:
    python test_file.py --csv results.csv

    # Limit files per language (for quick smoke tests):
    python test_file.py --limit 50
"""

import os
import sys
import csv
import time
import argparse
import requests
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

DATASET_DIR = Path(__file__).parent / "DataSet" / "Indian_Languages_Audio_Dataset"
DETECT_ENDPOINT = "/detect"
THRESHOLD = 0.60  # mirrors WavLM.py


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SampleResult:
    """Stores the result of a single audio file evaluation."""
    filepath: str
    language: str
    audio_name: str          # e.g. "1002"
    ground_truth: str        # Always "REAL" for this dataset
    predicted: str           # "REAL" or "FAKE"
    avg_confidence: float    # average_spoof_confidence from API
    peak_confidence: float   # peak_spoof_confidence from API
    windows: int
    correct: bool
    duration_ms: float       # inference latency


@dataclass
class MetricsBucket:
    """Accumulator for computing metrics on a group of samples."""
    name: str
    tp: int = 0   # True Positive  (FAKE correctly detected)
    tn: int = 0   # True Negative  (REAL correctly kept)
    fp: int = 0   # False Positive (REAL wrongly called FAKE)
    fn: int = 0   # False Negative (FAKE wrongly called REAL)
    total: int = 0

    def add(self, ground_truth: str, predicted: str):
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
        """Accuracy on REAL samples only (Specificity / TNR)."""
        total_real = self.tn + self.fp
        return self.tn / total_real if total_real else 0.0

    @property
    def false_positive_rate(self) -> float:
        """Rate at which REAL speech is wrongly called FAKE."""
        total_real = self.tn + self.fp
        return self.fp / total_real if total_real else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Dataset discovery
# ──────────────────────────────────────────────────────────────────────────────

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def discover_samples(dataset_dir: Path, limit_per_lang: int | None = None) -> list[dict]:
    """
    Walk DataSet/Indian_Languages_Audio_Dataset/{language}/ and collect files.

    All files are ground-truth REAL (genuine human speech).

    Returns a list of dicts with keys:
        filepath, language, audio_name, ground_truth
    """
    samples = []

    for lang_dir in sorted(dataset_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        language = lang_dir.name  # "Hindi", "Bengali", etc.

        lang_files = sorted(
            [f for f in lang_dir.iterdir() if f.suffix.lower() in AUDIO_EXTENSIONS]
        )

        if limit_per_lang is not None:
            lang_files = lang_files[:limit_per_lang]

        for audio_file in lang_files:
            samples.append({
                "filepath": str(audio_file),
                "language": language,
                "audio_name": audio_file.stem,
                "ground_truth": "REAL",  # All files are real human speech
            })

    return samples


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────

def run_inference(filepath: str, base_url: str) -> dict:
    """
    POST an audio file to /detect and return the JSON response.
    Raises on HTTP errors.
    """
    url = base_url.rstrip("/") + DETECT_ENDPOINT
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


# ──────────────────────────────────────────────────────────────────────────────
# Pretty printing helpers
# ──────────────────────────────────────────────────────────────────────────────

# ANSI colors (works in Windows Terminal, PowerShell 7+, and most terminals)
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"


def color_pct(value: float, good_thresh=0.80, warn_thresh=0.60) -> str:
    """Color-code a percentage value."""
    pct = f"{value * 100:.1f}%"
    if value >= good_thresh:
        return f"{GREEN}{pct}{RESET}"
    elif value >= warn_thresh:
        return f"{YELLOW}{pct}{RESET}"
    else:
        return f"{RED}{pct}{RESET}"


def print_header(title: str):
    width = 80
    print(f"\n{BOLD}{'=' * width}{RESET}")
    print(f"{BOLD}{title.center(width)}{RESET}")
    print(f"{BOLD}{'=' * width}{RESET}")


def print_metrics_table(buckets: list[MetricsBucket], title: str):
    """Print a formatted table of metrics for a list of buckets."""
    print(f"\n{CYAN}{BOLD}> {title}{RESET}")
    header = f"  {'Category':<20} {'Samples':>7}  {'Accuracy':>10}  {'Correct':>9}  {'False FAKE':>11}  {'FP Rate':>9}"
    print(f"{DIM}{header}{RESET}")
    print(f"  {'-' * 75}")

    for b in buckets:
        correct = b.tn + b.tp
        fp_rate_str = color_pct(1.0 - b.false_positive_rate)  # Invert: higher = better
        print(
            f"  {b.name:<20} {b.total:>7}  "
            f"{color_pct(b.accuracy):>19}  "
            f"{correct:>9}  "
            f"{RED}{b.fp:>11}{RESET}  "
            f"{fp_rate_str:>18}"
        )


def print_failure_details(results: list[SampleResult]):
    """Print details for every misclassified sample (false positives)."""
    failures = [r for r in results if not r.correct]
    if not failures:
        print(f"\n  {GREEN}No misclassifications! All real speech correctly identified.{RESET}")
        return

    print(f"\n{CYAN}{BOLD}> False Positives — Real Speech Wrongly Called FAKE ({len(failures)}){RESET}")
    print(f"  {'File':<45} {'Language':<12} {'Confidence':>12}  {'Peak':>8}")
    print(f"  {'-' * 80}")

    # Sort by confidence (highest false positive confidence first)
    failures.sort(key=lambda r: r.avg_confidence, reverse=True)

    for r in failures:
        rel = os.path.relpath(r.filepath, DATASET_DIR)
        print(
            f"  {rel:<45} "
            f"{r.language:<12} "
            f"{RED}{r.avg_confidence:>11.4f}{RESET}  "
            f"{r.peak_confidence:>8.4f}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation pipeline
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate WavLM deepfake detector on Indian Languages Audio Dataset (all REAL speech)."
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the running WavLM FastAPI server (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to export per-file results as CSV (optional).",
    )
    parser.add_argument(
        "--dataset",
        default=str(DATASET_DIR),
        help=f"Path to Indian_Languages_Audio_Dataset root (default: {DATASET_DIR})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit files per language for quick smoke tests (e.g. --limit 50).",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_dir():
        print(f"{RED}ERROR: DataSet directory not found: {dataset_path}{RESET}")
        sys.exit(1)

    # -- Step 1: Discover all samples --------------------------------------
    samples = discover_samples(dataset_path, limit_per_lang=args.limit)

    # Count per language
    lang_counts = defaultdict(int)
    for s in samples:
        lang_counts[s["language"]] += 1

    print_header("WavLM Deepfake Detector  —  Indian Languages Benchmark")
    print(f"  Dataset    : {dataset_path}")
    print(f"  Server     : {args.url}")
    print(f"  Total Files: {len(samples)} (all ground-truth REAL)")
    print(f"  Languages  : {len(lang_counts)}")
    if args.limit:
        print(f"  Limit      : {args.limit} files per language")
    print(f"  Threshold  : {THRESHOLD}")
    print(f"\n  Per-language breakdown:")
    for lang in sorted(lang_counts):
        print(f"    {lang:<15} {lang_counts[lang]:>5} files")

    if not samples:
        print(f"{RED}No audio files found. Check your DataSet/ folder.{RESET}")
        sys.exit(1)

    # -- Step 2: Run inference on every file --------------------------------
    results: list[SampleResult] = []
    total = len(samples)
    errors = 0

    print(f"\n{BOLD}Running inference...{RESET}\n")

    for i, sample in enumerate(samples, 1):
        rel = os.path.relpath(sample["filepath"], dataset_path)
        print(f"  [{i:>5}/{total}] {rel:<45}", end="  ", flush=True)

        try:
            data = run_inference(sample["filepath"], args.url)
        except requests.exceptions.ConnectionError:
            print(f"\n{RED}ERROR: Cannot connect to {args.url}. Is the WavLM server running?{RESET}")
            print(f"{YELLOW}Start it with: uvicorn WavLM:app --host 0.0.0.0 --port 8000{RESET}")
            sys.exit(1)
        except Exception as e:
            print(f"{RED}FAIL ({e}){RESET}")
            errors += 1
            continue

        result = SampleResult(
            filepath=sample["filepath"],
            language=sample["language"],
            audio_name=sample["audio_name"],
            ground_truth=sample["ground_truth"],
            predicted=data["verdict"],
            avg_confidence=data["average_spoof_confidence"],
            peak_confidence=data["peak_spoof_confidence"],
            windows=data["windows_analyzed"],
            correct=data["verdict"] == sample["ground_truth"],
            duration_ms=data.get("_elapsed_ms", 0),
        )
        results.append(result)

        status = f"{GREEN}OK{RESET}" if result.correct else f"{RED}FALSE POSITIVE{RESET}"
        print(f"-> {data['verdict']:<4}  conf={result.avg_confidence:.4f}  {status}  ({result.duration_ms:.0f}ms)")

    if not results:
        print(f"{RED}No results collected. Aborting.{RESET}")
        sys.exit(1)

    # -- Step 3: Compute metrics across all dimensions ----------------------

    # Overall
    overall = MetricsBucket("Overall")
    for r in results:
        overall.add(r.ground_truth, r.predicted)

    # By language
    by_language: dict[str, MetricsBucket] = {}
    for r in results:
        b = by_language.setdefault(r.language, MetricsBucket(r.language))
        b.add(r.ground_truth, r.predicted)

    # Confidence distribution for analysis
    confidences = [r.avg_confidence for r in results]

    # -- Step 4: Print results ----------------------------------------------
    print_header("RESULTS")
    print_metrics_table([overall], "Overall")
    print_metrics_table(sorted(by_language.values(), key=lambda b: b.name), "By Language")

    # Failure details
    print_header("FALSE POSITIVE ANALYSIS")
    print_failure_details(results)

    # Confidence statistics
    print(f"\n{CYAN}{BOLD}> Spoof Confidence Distribution (lower = better for REAL speech){RESET}")
    print(f"  Mean  : {sum(confidences) / len(confidences):.4f}")
    print(f"  Min   : {min(confidences):.4f}")
    print(f"  Max   : {max(confidences):.4f}")
    median = sorted(confidences)[len(confidences) // 2]
    print(f"  Median: {median:.4f}")

    # Count by confidence brackets
    low = sum(1 for c in confidences if c < 0.20)
    mid = sum(1 for c in confidences if 0.20 <= c < 0.60)
    high = sum(1 for c in confidences if c >= 0.60)
    print(f"\n  < 0.20 (confident REAL) : {GREEN}{low:>6}{RESET}  ({low/len(confidences)*100:.1f}%)")
    print(f"  0.20 — 0.60 (uncertain): {YELLOW}{mid:>6}{RESET}  ({mid/len(confidences)*100:.1f}%)")
    print(f"  >= 0.60 (called FAKE)  : {RED}{high:>6}{RESET}  ({high/len(confidences)*100:.1f}%)")

    # Latency summary
    latencies = [r.duration_ms for r in results]
    print(f"\n{CYAN}{BOLD}> Latency{RESET}")
    print(f"  Mean : {sum(latencies) / len(latencies):.0f} ms")
    print(f"  Min  : {min(latencies):.0f} ms")
    print(f"  Max  : {max(latencies):.0f} ms")

    # -- Step 5: Export CSV (optional) --------------------------------------

    if args.csv:
        csv_path = Path(args.csv)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "filepath", "language", "audio_name",
                "ground_truth", "predicted", "correct",
                "avg_spoof_confidence", "peak_spoof_confidence",
                "windows_analyzed", "latency_ms",
            ])
            for r in results:
                writer.writerow([
                    os.path.relpath(r.filepath, dataset_path),
                    r.language, r.audio_name,
                    r.ground_truth, r.predicted, r.correct,
                    f"{r.avg_confidence:.4f}", f"{r.peak_confidence:.4f}",
                    r.windows, f"{r.duration_ms:.0f}",
                ])
        print(f"\n  {GREEN}Results exported to {csv_path}{RESET}")

    if errors:
        print(f"\n  {YELLOW}Skipped {errors} files due to errors.{RESET}")

    # -- Final verdict ------------------------------------------------------

    print_header("SUMMARY")
    acc = overall.accuracy
    print(f"  Overall Accuracy      : {color_pct(acc)}  ({overall.tn}/{overall.total} correctly labeled REAL)")
    print(f"  False Positive Count  : {RED}{overall.fp}{RESET}  (real speech wrongly called FAKE)")
    print(f"  False Positive Rate   : {color_pct(1.0 - overall.false_positive_rate):>0}  (lower FPR = better)")
    print()

    if acc >= 0.95:
        print(f"  {GREEN}{BOLD}★ EXCELLENT — Model accuracy >= 95% on Indian languages{RESET}")
    elif acc >= 0.85:
        print(f"  {GREEN}{BOLD}★ GOOD — Model accuracy >= 85%{RESET}")
    elif acc >= 0.70:
        print(f"  {YELLOW}{BOLD}★ FAIR — Model accuracy >= 70%, some false positives{RESET}")
    elif acc >= 0.50:
        print(f"  {YELLOW}{BOLD}★ MEDIOCRE — Model accuracy >= 50%, many false positives{RESET}")
    else:
        print(f"  {RED}{BOLD}★ POOR — Model accuracy < 50%, mostly misclassifying real speech as FAKE{RESET}")
        print(f"  {RED}  The model may not generalize well to Indian language audio.{RESET}")

    print()


if __name__ == "__main__":
    main()
