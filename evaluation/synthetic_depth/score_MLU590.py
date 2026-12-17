"""Estimate depth and score foreground pixels on MLU590."""

import argparse
from pathlib import Path

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from evaluation.synthetic_depth.score import score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zoe", action="store_true")
    score(Path("/outputs"), zoe=parser.parse_args().zoe, device="mlu:0")
