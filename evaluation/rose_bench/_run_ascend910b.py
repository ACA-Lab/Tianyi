"""Score the 60 paired ROSE-Bench clips in the 910B image."""

import argparse
from functools import partial
from pathlib import Path

from evaluation.rose_bench.evaluate import evaluate
from tianyi.platforms.Ascend_910B.device import use_fp32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    inference = None
    if not args.score_only:
        use_fp32()
        from tianyi.models.rose.infer import generate, load_pipeline

        inference = partial(load_pipeline, "npu:0"), generate
    evaluate(Path("/outputs"), args.score_only, "cpu", inference=inference)


if __name__ == "__main__":
    main()
