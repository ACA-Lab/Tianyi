"""Evaluate RetinaFace on the WIDER FACE 100-image validation subset."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    from evaluation.wider_face.evaluate import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["facexlib_retinaface"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/wider-face-mlu590")
    )
    args = parser.parse_args()
    evaluate(
        args.output_dir, ROOT / "tianyi/platforms/MLU_590/facexlib_retinaface/run.sh"
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
