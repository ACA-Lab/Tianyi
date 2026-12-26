"""Run ROSE-Bench in the shared MLU590 container."""

import argparse
from functools import partial
from pathlib import Path

from evaluation.rose_bench.evaluate import evaluate
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.rose.infer import DEVICE, prepare_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    inference = None
    if args.score_only:
        set_precision()
    else:
        prepare_runtime()
        from tianyi.models.rose.infer import generate, load_pipeline

        inference = partial(load_pipeline, DEVICE), generate
    evaluate(Path("/outputs"), args.score_only, DEVICE, inference=inference)


if __name__ == "__main__":
    main()
