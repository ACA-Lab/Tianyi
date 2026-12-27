import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    paths = {"wan21_vae": "/opt/wan-vae", "prunavaed": "/opt/tianyi/prunavaed"}
    evaluate("davis_video_vae", list(paths), "davis", python_paths=paths)
