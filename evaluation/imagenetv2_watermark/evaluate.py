"""Evaluate watermark recovery on 100 ImageNetV2 images across four A100 GPUs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("imagenetv2_watermark", __doc__, profile="a100-cu117-watermark-eval")
