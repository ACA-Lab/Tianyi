"""Evaluate the 99 paired Cosmos3 prompts with both native safety checks."""

import argparse
from pathlib import Path

from evaluation.cosmos3_geneval.protocol import POSITIONS
from evaluation.geneval.evaluate_MUXIC500 import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/cosmos3_super_t2i/geneval99_muxic500"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    metrics = evaluate(
        "cosmos3_super_t2i",
        args.output_dir,
        count=len(POSITIONS),
        positions=POSITIONS,
        score_only=args.score_only,
    )
    print(
        f"GenEval ({metrics['geneval_records']}/100 paired images): {metrics['geneval_overall']:.5f}"
    )


if __name__ == "__main__":
    main()
