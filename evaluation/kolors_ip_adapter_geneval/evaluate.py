"""Measure GenEval prompt adherence with the fixed Kolors reference portrait."""

import argparse
import shutil
from pathlib import Path

from evaluation.geneval.evaluate import evaluate
from evaluation.zip_members import file_hash

REFERENCE_SHA256 = "390389d699c9f90c4e6d1421de612b1434c58a161376d2abbee584e0cdff511d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, help="reference.png from the archived evaluation"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/kolors_ip_adapter_plus/geneval100"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    if not args.score_only:
        if args.reference is None:
            parser.error("--reference is required for inference")
        if file_hash(args.reference) != REFERENCE_SHA256:
            raise ValueError("The reference PNG differs from the fixed GenEval input")
        directory.mkdir(parents=True, exist_ok=True)
        reference = directory / "reference.png"
        if args.reference.resolve() != reference.resolve():
            shutil.copyfile(args.reference, reference)
    result = evaluate(
        "kolors_ip_adapter_plus",
        directory,
        fixed_reference="/outputs/reference.png",
        score_only=args.score_only,
    )
    print(
        f"GenEval ({result['geneval_records']} images): {result['geneval_overall']:.5f}"
    )


if __name__ == "__main__":
    main()
