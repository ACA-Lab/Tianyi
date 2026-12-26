"""Score Krea 2 style-conditioned text adherence on MetaX C500."""

import argparse
from pathlib import Path

from evaluation.geneval.evaluate_MUXIC500 import evaluate
from evaluation.krea2_style.evaluate import PROMPT_SUFFIX, prepare_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/krea2_style_reference")
    )
    args = parser.parse_args()
    directory = args.output_dir / "geneval100_muxic500"
    metrics = evaluate(
        "krea2_style_reference",
        directory,
        fixed_reference=prepare_reference(directory),
        prompt_suffix=PROMPT_SUFFIX,
    )
    print(f"GenEval (100 images): {metrics['geneval_overall']:.5f} · {directory}")


if __name__ == "__main__":
    main()
