import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = "/opt/wan-vae"
    evaluate("pexels_reconstruction", ["lightx2v_wan21_vae"], "pexels")
