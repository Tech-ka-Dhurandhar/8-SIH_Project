"""
test_file_english.py -- Evaluation Benchmark for English Audio Dataset (UK & USA)
================================================================================

Runs the WavLM deepfake detector against the English audio dataset:
    DataSet/Data Set English/
    |-- UK/
    |   |-- female/  (speakers 1-5)  ->  original.m4a (REAL) + synthetic_{1,2,3}.mp3 (FAKE)
    |   `-- male/    (speakers 1-5)  ->  original.wav (FAKE) + synthetic_{1,2,3}.mp3 (FAKE)
    `-- USA/
        |-- female/  (speakers 1-5)  ->  original.mp3 (FAKE) + synthetic_{1,2,3}.mp3 (FAKE)
        `-- male/    (speakers 1-5)  ->  original.m4a (REAL) + synthetic_{1,2,3}.mp3 (FAKE)

Ground Truth:
    * .m4a files      -> REAL (genuine human voice, 10 files)
    * .wav & .mp3     -> FAKE (synthetic / cloned voice, 70 files)

Total: 80 files (10 REAL, 70 FAKE)

Usage:
    # 1. Start the server in another terminal:
    #    uvicorn WavLM:app --host 0.0.0.0 --port 8000 --reload
    #
    # 2. Run the evaluation:
    python test_file_english.py
    #
    # 3. Export detailed per-file results to CSV:
    python test_file_english.py --csv results_english.csv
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

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

DATASET_DIR = Path(__file__).parent / "DataSet" / "Data Set English"
DETECT_ENDPOINT = "/detect"
THRESHOLD = 0.60  # Decision boundary in WavLM.py


# ------------------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------------------

@dataclass
class SampleResult:
    """Stores the evaluation result of a single audio sample."""
    filepath: str
    country: str             # "UK" or "USA"
    gender: str              # "female" or "male"
    speaker_id: str          # "1", "2", ...
    audio_name: str          # "original", "synthetic_1", etc.
    file_format: str         # ".m4a", ".wav", ".mp3"
    ground_truth: str        # "REAL" or "FAKE"
    predicted: str           # "REAL" or "FAKE"
    avg_confidence: float    # Average spoof probability
    peak_confidence: float   # Maximum spoof probability across chunks
    windows: int             # Number of 3-second windows evaluated
    correct: bool            # True if predicted == ground_truth
    duration_ms: float       # HTTP round-trip latency


@dataclass
class MetricsBucket:
    """Computes precision, recall, F1, and accuracy for a group of samples."""
    name: str
    tp: int = 0   # True Positive  (FAKE correctly identified)
    tn: int = 0   # True Negative  (REAL correctly identified)
    fp: int = 0   # False Positive (REAL wrongly flagged as FAKE)
    fn: int = 0   # False Negative (FAKE wrongly missed as REAL)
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
        """Specificity / True Negative Rate."""
        total_real = self.tn + self.fp
        return self.tn / total_real if total_real else 0.0

    @property
    def fake_accuracy(self) -> float:
        """Sensitivity / True Positive Rate."""
        total_fake = self.tp + self.fn
        return self.tp / total_fake if total_fake else 0.0


# ------------------------------------------------------------------------------
# Dataset discovery
# ------------------------------------------------------------------------------

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def discover_samples(dataset_dir: Path) -> list[dict]:
    """
    Walks DataSet/Data Set English/{country}/{gender}/{speaker_id}/
    Labels 'original.*' as REAL and 'synthetic_*.*' as FAKE.
    """
    samples = []

    for country_dir in sorted(dataset_dir.iterdir()):
        if not country_dir.is_dir():
            continue
        country = country_dir.name  # "UK" or "USA"

        for gender_dir in sorted(country_dir.iterdir()):
            if not gender_dir.is_dir():
                continue
            gender = gender_dir.name  # "female" or "male"

            for speaker_dir in sorted(gender_dir.iterdir()):
                if not speaker_dir.is_dir():
                    continue
                speaker_id = speaker_dir.name  # "1", "2", ...

                for audio_file in sorted(speaker_dir.iterdir()):
                    if audio_file.suffix.lower() not in AUDIO_EXTENSIONS:
                        continue

                    # Ground Truth: Only .m4a files are human (REAL); rest all (.wav, .mp3) are synthetic (FAKE)
                    ground_truth = "REAL" if audio_file.suffix.lower() == ".m4a" else "FAKE"

                    samples.append({
                        "filepath": str(audio_file),
                        "country": country,
                        "gender": gender,
                        "speaker_id": speaker_id,
                        "audio_name": audio_file.stem,
                        "file_format": audio_file.suffix.lower(),
                        "ground_truth": ground_truth,
                    })

    return samples


# ------------------------------------------------------------------------------
# Inference Client
# ------------------------------------------------------------------------------

def run_inference(filepath: str, base_url: str) -> dict:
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


# ------------------------------------------------------------------------------
# Formatting & Reports
# ------------------------------------------------------------------------------

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"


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


def print_failures(results: list[SampleResult], dataset_dir: Path):
    failures = [r for r in results if not r.correct]
    if not failures:
        print(f"\n  {GREEN}* Perfect Score! 0 misclassifications across all files.{RESET}")
        return

    print(f"\n{CYAN}{BOLD}> Misclassified Samples ({len(failures)} errors){RESET}")
    print(f"  {'Sample Path':<48} {'Truth':>6}  {'Predicted':>9}  {'Confidence':>12}  {'Type':<15}")
    print(f"  {'-' * 95}")

    for r in failures:
        rel = os.path.relpath(r.filepath, dataset_dir)
        truth_col = GREEN if r.ground_truth == "REAL" else RED
        pred_col = RED if r.predicted == "FAKE" else YELLOW
        err_type = "False Positive" if r.ground_truth == "REAL" else "False Negative"
        print(
            f"  {rel:<48} "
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
        description="Benchmark WavLM deepfake detector against English dataset (UK & USA)."
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of running WavLM FastAPI service (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--dataset",
        default=str(DATASET_DIR),
        help=f"Path to 'Data Set English' root directory (default: {DATASET_DIR})",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to export per-file evaluation details as CSV",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_dir():
        print(f"{RED}ERROR: Dataset directory not found: {dataset_path}{RESET}")
        sys.exit(1)

    samples = discover_samples(dataset_path)
    if not samples:
        print(f"{RED}No audio files found in {dataset_path}.{RESET}")
        sys.exit(1)

    num_real = sum(1 for s in samples if s["ground_truth"] == "REAL")
    num_fake = sum(1 for s in samples if s["ground_truth"] == "FAKE")

    print_header("WavLM Deepfake Detector -- English Dataset Benchmark (UK / USA)")
    print(f"  Dataset    : {dataset_path}")
    print(f"  Server URL : {args.url}")
    print(f"  Samples    : {len(samples)} total ({num_real} REAL human / {num_fake} FAKE synthetic)")
    print(f"  Threshold  : {THRESHOLD}")

    results: list[SampleResult] = []
    total = len(samples)

    print(f"\n{BOLD}Running inference...{RESET}\n")

    for i, s in enumerate(samples, 1):
        rel = os.path.relpath(s["filepath"], dataset_path)
        tag = f"{GREEN}REAL{RESET}" if s["ground_truth"] == "REAL" else f"{RED}FAKE{RESET}"
        print(f"  [{i:>2}/{total}] {rel:<45} ({tag})", end="  ", flush=True)

        try:
            resp = run_inference(s["filepath"], args.url)
        except requests.exceptions.ConnectionError:
            print(f"\n{RED}ERROR: Could not connect to {args.url}. Is the WavLM server running?{RESET}")
            print(f"{YELLOW}Start it with: uvicorn WavLM:app --host 0.0.0.0 --port 8000 --reload{RESET}")
            sys.exit(1)
        except Exception as e:
            print(f"{RED}FAIL ({e}){RESET}")
            continue

        pred = resp["verdict"]
        correct = (pred == s["ground_truth"])
        result = SampleResult(
            filepath=s["filepath"],
            country=s["country"],
            gender=s["gender"],
            speaker_id=s["speaker_id"],
            audio_name=s["audio_name"],
            file_format=s["file_format"],
            ground_truth=s["ground_truth"],
            predicted=pred,
            avg_confidence=resp["average_spoof_confidence"],
            peak_confidence=resp["peak_spoof_confidence"],
            windows=resp["windows_analyzed"],
            correct=correct,
            duration_ms=resp.get("_elapsed_ms", 0),
        )
        results.append(result)

        flag = f"{GREEN}PASS{RESET}" if correct else f"{RED}FAIL{RESET}"
        print(f"-> {pred:<4}  conf={result.avg_confidence:.4f}  {flag}  ({result.duration_ms:.0f}ms)")

    if not results:
        print(f"{RED}No results recorded.{RESET}")
        sys.exit(1)

    # -- Grouping Metrics ------------------------------------------------------
    overall = MetricsBucket("Overall")
    by_country = defaultdict(lambda: MetricsBucket(""))
    by_gender = defaultdict(lambda: MetricsBucket(""))
    by_country_gender = defaultdict(lambda: MetricsBucket(""))
    by_audio_type = defaultdict(lambda: MetricsBucket(""))
    by_format = defaultdict(lambda: MetricsBucket(""))
    by_speaker = defaultdict(lambda: MetricsBucket(""))

    for r in results:
        overall.add(r.ground_truth, r.predicted)

        by_country[r.country].name = r.country
        by_country[r.country].add(r.ground_truth, r.predicted)

        by_gender[r.gender].name = r.gender
        by_gender[r.gender].add(r.ground_truth, r.predicted)

        cg_key = f"{r.country}/{r.gender}"
        by_country_gender[cg_key].name = cg_key
        by_country_gender[cg_key].add(r.ground_truth, r.predicted)

        by_audio_type[r.audio_name].name = r.audio_name
        by_audio_type[r.audio_name].add(r.ground_truth, r.predicted)

        by_format[r.file_format].name = r.file_format
        by_format[r.file_format].add(r.ground_truth, r.predicted)

        spk_key = f"{r.country}/{r.gender}/spk-{r.speaker_id}"
        by_speaker[spk_key].name = spk_key
        by_speaker[spk_key].add(r.ground_truth, r.predicted)

    # -- Output Tables ---------------------------------------------------------
    print_header("EVALUATION RESULTS")
    print_metrics_table([overall], "Overall Performance")
    print_confusion_matrix(overall)
    print_metrics_table(sorted(by_country.values(), key=lambda b: b.name), "By Country / Accent")
    print_metrics_table(sorted(by_gender.values(), key=lambda b: b.name), "By Gender")
    print_metrics_table(sorted(by_country_gender.values(), key=lambda b: b.name), "By Country x Gender")
    print_metrics_table(sorted(by_audio_type.values(), key=lambda b: b.name), "By Audio Type (Original vs Synthetics)")
    print_metrics_table(sorted(by_format.values(), key=lambda b: b.name), "By Audio Format (.m4a, .wav, .mp3)")
    print_metrics_table(sorted(by_speaker.values(), key=lambda b: b.name), "Per Speaker (20 speakers)")

    print_header("ERROR & FAILURE ANALYSIS")
    print_failures(results, dataset_path)

    # Latency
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
                "filepath", "country", "gender", "speaker_id", "audio_name",
                "format", "ground_truth", "predicted", "correct",
                "avg_spoof_confidence", "peak_spoof_confidence",
                "windows_analyzed", "latency_ms"
            ])
            for r in results:
                writer.writerow([
                    os.path.relpath(r.filepath, dataset_path),
                    r.country, r.gender, r.speaker_id, r.audio_name,
                    r.file_format, r.ground_truth, r.predicted, r.correct,
                    f"{r.avg_confidence:.4f}", f"{r.peak_confidence:.4f}",
                    r.windows, f"{r.duration_ms:.1f}"
                ])
        print(f"\n  {GREEN}Results saved to {csv_path.resolve()}{RESET}")

    # Summary
    print_header("SUMMARY")
    acc = overall.accuracy
    print(f"  Overall Accuracy : {color_pct(acc)}")
    print(f"  REAL Accuracy    : {color_pct(overall.real_accuracy)}  ({overall.tn}/{overall.tn + overall.fp} human voices identified)")
    print(f"  FAKE Accuracy    : {color_pct(overall.fake_accuracy)}  ({overall.tp}/{overall.tp + overall.fn} synthetics detected)")
    print(f"  Precision (FAKE) : {color_pct(overall.precision)}")
    print(f"  Recall (FAKE)    : {color_pct(overall.recall)}")
    print(f"  F1-Score (FAKE)  : {color_pct(overall.f1)}")
    print()


if __name__ == "__main__":
    main()
