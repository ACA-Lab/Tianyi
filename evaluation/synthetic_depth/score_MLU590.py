"""Estimate depth and score foreground pixels on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from evaluation.synthetic_depth.score import score

    score(Path("/outputs"), device="mlu:0")
