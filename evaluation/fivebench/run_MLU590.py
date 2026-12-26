"""Run one FiVE-Bench stage with its pinned Transformers version."""

import argparse
from pathlib import Path

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "score"])
    args = parser.parse_args()
    prepare_runtime()

    from evaluation.fivebench.evaluate import evaluate, generate, load_samples

    output = Path("/outputs")
    videos = output / "videos"
    samples = list(load_samples())
    if args.stage == "generate":
        generate(samples, videos, device="mlu:0")
    else:
        evaluate(samples, videos, output, "mlu:0", ssim_device="cpu")


if __name__ == "__main__":
    main()
