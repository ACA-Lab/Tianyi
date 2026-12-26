"""Evaluate FaceXLib RetinaFace on WIDER FACE on MetaX C500."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("facexlib_retinaface",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    from evaluation.wider_face.evaluate import evaluate

    output = args.output_dir or ROOT / "outputs" / args.model / "wider_face"
    evaluate(output, ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh")


if __name__ == "__main__":
    main()
