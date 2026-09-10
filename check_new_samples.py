"""
Root forwarder for check_new_samples.py located in WavLM/
Allows running `python check_new_samples.py` directly from the repository root.
"""
import sys
from pathlib import Path

# Add WavLM directory to sys.path
wavlm_dir = Path(__file__).resolve().parent / "WavLM"
if str(wavlm_dir) not in sys.path:
    sys.path.insert(0, str(wavlm_dir))

import check_new_samples

if __name__ == "__main__":
    check_new_samples.main()
