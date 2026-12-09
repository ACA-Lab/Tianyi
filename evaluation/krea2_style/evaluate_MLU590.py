"""Score Krea 2 style-conditioned text adherence on MLU590."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.geneval.evaluate_MLU590 import evaluate
from evaluation.krea2_style.evaluate import prepare_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["krea2_style_reference"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    base = args.output_dir or Path("outputs") / args.model
    directory = base / "geneval100-mlu590"
    reference = prepare_reference(directory)
    metrics = evaluate(
        args.model,
        directory,
        100,
        fixed_reference=Path("/outputs") / reference,
        prompt_suffix=", same painted style as the reference image",
    )
    print(f"GenEval (100 images): {metrics['geneval_overall']:.5f} · {directory}")


if __name__ == "__main__":
    main()
