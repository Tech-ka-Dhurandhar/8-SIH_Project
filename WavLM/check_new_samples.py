"""
check_new_samples.py -- Audio Analysis & Deepfake Verification Tool
==================================================================

A specialized script to inspect, analyze, and benchmark audio recordings for
voice cloning / synthetic speech using the WavLM Base+ model, with optional
scam intent classification.

Key Features:
  * Automatically evaluates 'DataSet/Custom data set 2' (or any custom folder/file).
  * Audio Signal Inspection: Duration, sample rate, channels, RMS energy, silence check.
  * Deepfake / Voice-Cloning Detection: Direct in-process GPU/CPU inference with WavLM.
  * Window Analysis: Slices audio into 3s sliding windows and calculates average & peak spoof scores.
  * Risk Rating & Visual Confidence Meter: Formatted terminal bar and color-coded risk tags.
  * Ground Truth Auto-Detection: Recognizes 'Human' / 'Real' and 'Cloned' / 'Fake' directory structures.
  * Metrics Report: Computes Accuracy, Precision, Recall, F1, and Confusion Matrix.
  * Optional Full-Pipeline Mode (--scam): Runs Whisper transcription and DistilBERT scam classification.
  * Drag-and-Drop / Single-File Mode: Supports testing individual audio files directly.
  * Automatic CSV Export: Saves structured results for audits and presentations.

Usage:
  # Check default new sample dataset ('DataSet/Custom data set 2')
  python check_new_samples.py

  # Check a specific audio file
  python check_new_samples.py --file "DataSet/Custom data set 2/Human/Human.wav"

  # Check a custom directory
  python check_new_samples.py --dir "path/to/my_audios"

  # Show detailed per-window score timelines
  python check_new_samples.py --details

  # Run full multi-modal check (WavLM Deepfake + Whisper/DistilBERT Scam Intent)
  python check_new_samples.py --scam

  # Custom threshold & CSV output
  python check_new_samples.py --threshold 0.65 --csv my_results.csv
"""

import os
import sys
import csv
import time
import argparse
import io
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict

# Windows terminal UTF-8 safety
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Terminal ANSI color constants
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
MAGENTA= "\033[95m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mp4"}

# Locate Project Root and WavLM directories dynamically
SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name.lower() == "wavlm":
    WAVLM_DIR = SCRIPT_DIR
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR
    WAVLM_DIR = PROJECT_ROOT / "WavLM"

DEFAULT_DATASET = WAVLM_DIR / "DataSet" / "Custom data set 2"
DEFAULT_CSV = WAVLM_DIR / "results_new_samples.csv"

# Add directories to sys.path for clean imports
for p in [str(PROJECT_ROOT), str(WAVLM_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)


# ------------------------------------------------------------------------------
# Data Structures
# ------------------------------------------------------------------------------

@dataclass
class AudioInspection:
    duration_s: float = 0.0
    samplerate: int = 0
    channels: int = 1
    rms_volume: float = 0.0
    peak_amplitude: float = 0.0
    is_silent: bool = False
    format: str = ""
    file_size_kb: float = 0.0


@dataclass
class EvaluationRecord:
    filepath: str
    rel_path: str
    ground_truth: str        # "REAL", "FAKE", or "UNKNOWN"
    predicted: str           # "REAL" or "FAKE"
    avg_confidence: float    # Average spoof probability (0.0 to 1.0)
    peak_confidence: float   # Max spoof probability across windows
    window_scores: list[float] = field(default_factory=list)
    windows_analyzed: int = 0
    risk_level: str = ""
    correct: bool | None = None
    latency_ms: float = 0.0
    inspection: AudioInspection | None = None
    # Optional multimodal scam fields
    scam_verdict: str | None = None
    scam_score: float | None = None
    transcript: str | None = None
    detected_lang: str | None = None


# ------------------------------------------------------------------------------
# Audio Signal Diagnostics
# ------------------------------------------------------------------------------

def inspect_audio_signal(filepath: Path) -> AudioInspection:
    """Extract acoustic properties, duration, sample rate, and volume health."""
    diag = AudioInspection(format=filepath.suffix.lower())
    try:
        diag.file_size_kb = filepath.stat().st_size / 1024.0
    except Exception:
        pass

    try:
        import soundfile as sf
        info = sf.info(str(filepath))
        diag.samplerate = info.samplerate
        diag.channels = info.channels
        diag.duration_s = info.duration
    except Exception:
        pass

    # Read bytes for RMS check
    try:
        with open(filepath, "rb") as f:
            raw_bytes = f.read()
        import WavLM
        waveform = WavLM.prepare_audio(raw_bytes)
        if diag.duration_s == 0.0:
            diag.duration_s = len(waveform) / 16000.0
        if diag.samplerate == 0:
            diag.samplerate = 16000
        
        rms = float(waveform.float().pow(2).mean().sqrt())
        peak = float(waveform.float().abs().max()) if len(waveform) > 0 else 0.0
        diag.rms_volume = round(rms, 5)
        diag.peak_amplitude = round(peak, 4)
        diag.is_silent = rms < 0.003
    except Exception:
        pass

    return diag


# ------------------------------------------------------------------------------
# Ground Truth Discovery
# ------------------------------------------------------------------------------

def infer_ground_truth(file_path: Path) -> str:
    """Infer ground truth from folder hierarchy or naming conventions."""
    parts = [p.lower() for p in file_path.parts]
    stem = file_path.stem.lower()

    # Directory based heuristics
    if any(p in ("real", "human", "genuine", "bonafide", "original") for p in parts[:-1]):
        return "REAL"
    if any(p in ("fake", "synthetic", "spoof", "cloned", "deepfake") for p in parts[:-1]):
        return "FAKE"

    # Filename based heuristics
    if any(stem.startswith(prefix) for prefix in ("human", "real", "orig", "o1", "o2", "o3")):
        return "REAL"
    if any(k in stem for k in ("cloned", "clone", "synth", "syn", "fake", "spoof")):
        return "FAKE"

    return "UNKNOWN"


def discover_audio_files(target_dir: Path) -> list[Path]:
    """Find all supported audio files in target directory."""
    files = []
    for f in target_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS:
            files.append(f)
    return sorted(files, key=lambda x: (x.parent.name, x.name))


# ------------------------------------------------------------------------------
# Visual Formatting Helpers
# ------------------------------------------------------------------------------

def format_confidence_bar(prob: float, width: int = 10) -> str:
    """Generate an ASCII visual progress bar for spoof probability."""
    prob = max(0.0, min(1.0, prob))
    filled = int(round(prob * width))
    bar = "█" * filled + "░" * (width - filled)
    pct = f"{prob * 100:5.1f}%"
    if prob >= 0.80:
        return f"{RED}[{bar}] {pct}{RESET}"
    elif prob >= 0.60:
        return f"{YELLOW}[{bar}] {pct}{RESET}"
    elif prob >= 0.35:
        return f"{CYAN}[{bar}] {pct}{RESET}"
    else:
        return f"{GREEN}[{bar}] {pct}{RESET}"


def determine_risk_level(prob: float) -> str:
    """Determine semantic risk category based on spoof probability."""
    if prob < 0.35:
        return f"{GREEN}GENUINE HUMAN{RESET}"
    elif prob < 0.60:
        return f"{CYAN}INCONCLUSIVE / LOW{RESET}"
    elif prob < 0.80:
        return f"{YELLOW}SUSPICIOUS / PROBABLE SPOOF{RESET}"
    else:
        return f"{RED}{BOLD}CONFIRMED CLONED / DEEPFAKE{RESET}"


def print_banner(title: str):
    w = 88
    print(f"\n{BOLD}{'=' * w}{RESET}")
    print(f"{BOLD}{title.center(w)}{RESET}")
    print(f"{BOLD}{'=' * w}{RESET}")


# ------------------------------------------------------------------------------
# Inference Engines
# ------------------------------------------------------------------------------

class DirectWavLMDetector:
    """Direct in-process WavLM inference on GPU/CPU."""
    def __init__(self, force_cpu: bool = False):
        import torch
        import numpy as np
        import WavLM
        
        self.torch = torch
        self.np = np
        self.WavLM = WavLM

        if force_cpu:
            self.device = torch.device("cpu")
            self.model = WavLM.model.to(self.device).float()
            print(f"  {YELLOW}Running WavLM in forced CPU mode.{RESET}")
        else:
            self.device = WavLM.DEVICE
            self.model = WavLM.model

        self.feature_extractor = WavLM.feature_extractor
        self.target_sample_rate = WavLM.TARGET_SAMPLE_RATE
        self.window_samples = WavLM.WINDOW_SAMPLES

    def predict(self, filepath: Path, threshold: float = 0.60) -> dict:
        t0 = time.perf_counter()
        with open(filepath, "rb") as f:
            file_bytes = f.read()

        audio = self.WavLM.prepare_audio(file_bytes)

        # Silence guard
        rms = float(self.torch.sqrt(self.torch.mean(audio.float()**2)))
        if rms < 0.003:
            return {
                "verdict": "SILENCE",
                "average_spoof_confidence": 0.0,
                "peak_spoof_confidence": 0.0,
                "window_scores": [],
                "windows_analyzed": 0,
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }

        # Pad if shorter than 1s
        if len(audio) < self.target_sample_rate:
            pad = self.target_sample_rate - len(audio)
            audio = self.torch.nn.functional.pad(audio, (0, pad))

        # Slice 3-second windows with 1.5s step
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

        input_values = inputs["input_values"].to(self.device)
        if self.device.type == "cuda":
            input_values = input_values.half()

        with self.torch.inference_mode():
            logits = self.model(input_values=input_values).logits
            probs = self.torch.softmax(logits, dim=-1)
            fake_scores = probs[:, 1].tolist()

        avg_spoof = float(self.np.mean(fake_scores))
        max_spoof = float(self.np.max(fake_scores))
        elapsed_ms = (time.perf_counter() - t0) * 1000

        verdict = "FAKE" if avg_spoof > threshold else "REAL"

        return {
            "verdict": verdict,
            "average_spoof_confidence": round(avg_spoof, 4),
            "peak_spoof_confidence": round(max_spoof, 4),
            "window_scores": [round(s, 4) for s in fake_scores],
            "windows_analyzed": len(chunks),
            "latency_ms": elapsed_ms,
        }


class ServerWavLMDetector:
    """Remote HTTP inference against running WavLM server."""
    def __init__(self, base_url: str):
        import requests
        self.requests = requests
        self.base_url = base_url.rstrip("/")

    def predict(self, filepath: Path, threshold: float = 0.60) -> dict:
        t0 = time.perf_counter()
        url = f"{self.base_url}/detect"
        filename = filepath.name
        ext = filepath.suffix.lower()
        mime_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
        }
        mime = mime_map.get(ext, "application/octet-stream")

        with open(filepath, "rb") as f:
            resp = self.requests.post(url, files={"file": (filename, f, mime)}, timeout=30.0)
        resp.raise_for_status()
        data = resp.json()

        avg_spoof = data.get("average_spoof_confidence", 0.0)
        verdict = "FAKE" if avg_spoof > threshold else "REAL"
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            "verdict": verdict,
            "average_spoof_confidence": round(avg_spoof, 4),
            "peak_spoof_confidence": round(data.get("peak_spoof_confidence", 0.0), 4),
            "window_scores": [],
            "windows_analyzed": data.get("windows_analyzed", 1),
            "latency_ms": elapsed_ms,
        }


class ScamIntentDetector:
    """Optional Whisper + DistilBERT pipeline for multi-modal check."""
    def __init__(self):
        print(f"\n{CYAN}Initializing Whisper & Scam Intent Classifier...{RESET}")
        from faster_whisper import WhisperModel
        from transformers import pipeline
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_dir = PROJECT_ROOT / "models" / "scam_detector"

        self.whisper = WhisperModel("large-v3-turbo", device=device, compute_type="float16" if device == "cuda" else "float32")
        self.classifier = pipeline("text-classification", model=str(model_dir), device=0 if device == "cuda" else -1)
        self.context_prompt = (
            "Indian caller discussing police, CBI, crime branch, customs parcel, "
            "Aadhaar card, PAN card, bank account freeze, OTP, fine, and urgent payment."
        )

    def analyze(self, filepath: Path) -> dict:
        segments, info = self.whisper.transcribe(
            str(filepath),
            task="translate",
            beam_size=3,
            temperature=0.0,
            vad_filter=True,
            initial_prompt=self.context_prompt
        )
        text = " ".join([seg.text for seg in segments]).strip()
        if not text:
            return {"lang": info.language, "transcript": "[SILENCE / UNINTELLIGIBLE]", "verdict": "SILENCE", "score": 0.0}

        pred = self.classifier(text)[0]
        return {
            "lang": info.language,
            "transcript": text,
            "verdict": pred["label"],
            "score": round(pred["score"], 4),
        }


# ------------------------------------------------------------------------------
# Evaluation & Report Printing
# ------------------------------------------------------------------------------

def print_summary_metrics(records: list[EvaluationRecord]):
    """Calculate and display aggregate benchmark performance metrics."""
    labeled = [r for r in records if r.ground_truth in ("REAL", "FAKE")]
    if not labeled:
        return

    tp = sum(1 for r in labeled if r.ground_truth == "FAKE" and r.predicted == "FAKE")
    tn = sum(1 for r in labeled if r.ground_truth == "REAL" and r.predicted == "REAL")
    fp = sum(1 for r in labeled if r.ground_truth == "REAL" and r.predicted == "FAKE")
    fn = sum(1 for r in labeled if r.ground_truth == "FAKE" and r.predicted == "REAL")

    total = len(labeled)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    real_total = tn + fp
    fake_total = tp + fn
    real_acc = tn / real_total if real_total else 0.0
    fake_acc = tp / fake_total if fake_total else 0.0

    print_banner("EVALUATION BENCHMARK SUMMARY")

    print(f"  {'Total Labeled Samples':<28}: {BOLD}{total}{RESET}")
    print(f"  {'Overall Accuracy':<28}: {BOLD}{acc * 100:.1f}%{RESET} ({tp + tn}/{total})")
    print(f"  {'Human Voice Accuracy (TN)':<28}: {GREEN if real_acc >= 0.8 else RED}{real_acc * 100:.1f}%{RESET} ({tn}/{real_total})")
    print(f"  {'Cloned Voice Accuracy (TP)':<28}: {GREEN if fake_acc >= 0.8 else RED}{fake_acc * 100:.1f}%{RESET} ({tp}/{fake_total})")
    print(f"  {'Precision (Fake)':<28}: {prec * 100:.1f}%")
    print(f"  {'Recall (Fake)':<28}: {rec * 100:.1f}%")
    print(f"  {'F1-Score (Fake)':<28}: {f1 * 100:.1f}%")

    # Confusion matrix
    print(f"\n  {CYAN}{BOLD}Confusion Matrix:{RESET}")
    print(f"                     Predicted REAL        Predicted CLONED")
    print(f"    Actual HUMAN     {GREEN}{tn:>8} (TN){RESET}         {RED}{fp:>8} (FP){RESET}")
    print(f"    Actual CLONED    {RED}{fn:>8} (FN){RESET}         {GREEN}{tp:>8} (TP){RESET}")

    # Failures
    failures = [r for r in labeled if r.correct is False]
    if failures:
        print(f"\n  {RED}{BOLD}Failed / Misclassified Samples ({len(failures)}):{RESET}")
        for f in failures:
            err = "False Positive (Real called Cloned)" if f.ground_truth == "REAL" else "False Negative (Cloned called Real)"
            print(f"    • {f.rel_path:<40} GT={f.ground_truth} Pred={f.predicted} Conf={f.avg_confidence*100:.1f}%  ({err})")
    else:
        print(f"\n  {GREEN}{BOLD}✔ 100% Correct! Zero classification errors recorded.{RESET}")

    # Latencies
    lats = [r.latency_ms for r in records if r.latency_ms > 0]
    if lats:
        print(f"\n  {CYAN}{BOLD}Inference Latency:{RESET}")
        print(f"    Average: {sum(lats)/len(lats):.1f} ms  |  Min: {min(lats):.1f} ms  |  Max: {max(lats):.1f} ms")


def export_csv(records: list[EvaluationRecord], csv_path: Path):
    """Write comprehensive evaluation results to CSV."""
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "relative_path", "ground_truth", "predicted_verdict", "result",
            "avg_spoof_prob", "peak_spoof_prob", "windows_analyzed", "duration_sec",
            "sample_rate", "channels", "rms_volume", "latency_ms", "scam_verdict",
            "scam_confidence", "transcript"
        ])
        for r in records:
            diag = r.inspection or AudioInspection()
            writer.writerow([
                Path(r.filepath).name,
                r.rel_path,
                r.ground_truth,
                r.predicted,
                "PASS" if r.correct is True else ("FAIL" if r.correct is False else "N/A"),
                f"{r.avg_confidence:.4f}",
                f"{r.peak_confidence:.4f}",
                r.windows_analyzed,
                f"{diag.duration_s:.2f}",
                diag.samplerate,
                diag.channels,
                f"{diag.rms_volume:.5f}",
                f"{r.latency_ms:.1f}",
                r.scam_verdict or "",
                f"{r.scam_score:.4f}" if r.scam_score is not None else "",
                r.transcript or ""
            ])
    print(f"\n  {GREEN}{BOLD}✔ Detailed results saved to:{RESET} {csv_path.resolve()}")


# ------------------------------------------------------------------------------
# Main Application Flow
# ------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Audio Analysis & Deepfake Verification for New Sample Audios."
    )
    parser.add_argument(
        "--file", "-f",
        default=None,
        help="Check a single audio file (e.g. --file path/to/sample.wav)",
    )
    parser.add_argument(
        "--dir", "-d",
        default=None,
        help=f"Path to audio directory to scan (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.60,
        help="Spoof decision threshold for FAKE verdict (default: 0.60)",
    )
    parser.add_argument(
        "--details", "-v",
        action="store_true",
        help="Show detailed window-by-window scores and audio properties for each file",
    )
    parser.add_argument(
        "--scam",
        action="store_true",
        help="Run full multi-modal pipeline (WavLM Deepfake + Whisper/DistilBERT Scam Intent)",
    )
    parser.add_argument(
        "--server",
        default=None,
        help="HTTP URL of running WavLM server (e.g. http://127.0.0.1:8000). If omitted, runs in-process GPU.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference instead of GPU",
    )
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
        help=f"Export path for CSV report (default: {DEFAULT_CSV.name})",
    )
    args = parser.parse_args()

    print_banner("SIH 2026: Audio Deepfake & Sample Verification Suite")

    # 1. Resolve Target Files
    target_files: list[Path] = []
    base_dir: Path = Path.cwd()

    if args.file:
        single_file = Path(args.file).resolve()
        if not single_file.is_file():
            print(f"{RED}ERROR: File not found: {single_file}{RESET}")
            sys.exit(1)
        target_files = [single_file]
        base_dir = single_file.parent
    else:
        target_dir = Path(args.dir).resolve() if args.dir else DEFAULT_DATASET
        if not target_dir.is_dir():
            print(f"{RED}ERROR: Target directory does not exist: {target_dir}{RESET}")
            print(f"{YELLOW}Hint: Pass --dir <path> or --file <path>{RESET}")
            sys.exit(1)
        base_dir = target_dir
        target_files = discover_audio_files(target_dir)

    if not target_files:
        print(f"{RED}No audio files found in: {base_dir}{RESET}")
        sys.exit(1)

    print(f"  Target Scope   : {base_dir}")
    print(f"  Found Files    : {len(target_files)} audio samples")
    print(f"  Spoof Threshold: {args.threshold:.2f}")
    print(f"  Inference Mode : {'HTTP Server (' + args.server + ')' if args.server else 'Direct In-Process (GPU/Torch)'}")
    print(f"  Multimodal Scam: {'ENABLED (Whisper + DistilBERT)' if args.scam else 'DISABLED (WavLM only)'}")

    # 2. Initialize Detectors
    if args.server:
        detector = ServerWavLMDetector(args.server)
    else:
        detector = DirectWavLMDetector(force_cpu=args.cpu)

    scam_detector = ScamIntentDetector() if args.scam else None

    # 3. Process Audio Samples
    records: list[EvaluationRecord] = []
    total = len(target_files)

    print(f"\n{BOLD}Analyzing audio samples...{RESET}\n")

    for idx, fpath in enumerate(target_files, 1):
        rel = str(fpath.relative_to(base_dir)) if fpath.is_relative_to(base_dir) else fpath.name
        gt = infer_ground_truth(fpath)

        # Inspect signal
        inspection = inspect_audio_signal(fpath)

        # Run WavLM
        try:
            pred_data = detector.predict(fpath, threshold=args.threshold)
        except Exception as e:
            print(f"  [{idx:>2}/{total}] {rel:<40} -> {RED}ERROR: {e}{RESET}")
            continue

        pred = pred_data["verdict"]
        avg_conf = pred_data["average_spoof_confidence"]
        peak_conf = pred_data["peak_spoof_confidence"]
        scores = pred_data.get("window_scores", [])
        windows = pred_data.get("windows_analyzed", 0)
        lat = pred_data.get("latency_ms", 0.0)

        correct = (pred == gt) if gt in ("REAL", "FAKE") else None

        # Optional Scam Detection
        scam_v = None
        scam_s = None
        scam_t = None
        scam_l = None
        if scam_detector:
            try:
                s_res = scam_detector.analyze(fpath)
                scam_v = s_res["verdict"]
                scam_s = s_res["score"]
                scam_t = s_res["transcript"]
                scam_l = s_res["lang"]
            except Exception as e:
                scam_v = f"ERR ({e})"

        record = EvaluationRecord(
            filepath=str(fpath),
            rel_path=rel,
            ground_truth=gt,
            predicted=pred,
            avg_confidence=avg_conf,
            peak_confidence=peak_conf,
            window_scores=scores,
            windows_analyzed=windows,
            risk_level=determine_risk_level(avg_conf),
            correct=correct,
            latency_ms=lat,
            inspection=inspection,
            scam_verdict=scam_v,
            scam_score=scam_s,
            transcript=scam_t,
            detected_lang=scam_l,
        )
        records.append(record)

        # Formatting line output
        gt_badge = f"{GREEN}REAL{RESET}" if gt == "REAL" else (f"{RED}CLONED{RESET}" if gt == "FAKE" else f"{DIM}UNKNOWN{RESET}")
        pred_badge = f"{GREEN}{BOLD}REAL (HUMAN){RESET}" if pred == "REAL" else f"{RED}{BOLD}CLONED (FAKE){RESET}"
        status_tag = f"{GREEN}[PASS]{RESET}" if correct is True else (f"{RED}[FAIL]{RESET}" if correct is False else f"{CYAN}[TEST]{RESET}")
        meter = format_confidence_bar(avg_conf)

        print(f"  [{idx:>2}/{total}] {rel[:38]:<38} GT: {gt_badge:<14} -> {pred_badge:<22} {meter}  {status_tag} ({lat:.0f}ms)")

        # Detailed breakdown per sample
        if args.details:
            silence_flag = f" {YELLOW}[SILENCE/LOW GAIN]{RESET}" if inspection.is_silent else ""
            print(f"       {DIM}├─ Audio: {inspection.duration_s:.1f}s | {inspection.samplerate}Hz | {inspection.channels}ch | RMS: {inspection.rms_volume:.4f}{silence_flag}{RESET}")
            print(f"       {DIM}├─ Windows: {windows} analyzed | Peak Spoof Score: {peak_conf*100:.1f}%{RESET}")
            if scores:
                scores_preview = ", ".join([f"{s:.2f}" for s in scores[:6]])
                if len(scores) > 6:
                    scores_preview += f", ... (+{len(scores)-6} more)"
                print(f"       {DIM}├─ Window Spoof Progression: [{scores_preview}]{RESET}")
            print(f"       {DIM}└─ Risk Assessment: {record.risk_level}{RESET}")

        if args.scam and scam_t:
            scam_col = RED if scam_v == "SCAM" else GREEN
            print(f"       {MAGENTA}[Intent Pipeline]{RESET} {scam_col}{scam_v}{RESET} ({scam_s*100:.1f}%) | Lang: {scam_l}")
            print(f"       {DIM}\"{scam_t[:95]}{'...' if len(scam_t) > 95 else ''}\"{RESET}")

    # 4. Summary & Benchmark Table
    print_summary_metrics(records)

    # 5. Save CSV
    if args.csv:
        export_csv(records, Path(args.csv).resolve())

    print()


if __name__ == "__main__":
    main()
