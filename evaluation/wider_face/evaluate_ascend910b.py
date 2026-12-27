"""Score RetinaFace detections on the WIDER FACE validation sample."""

import argparse
from pathlib import Path

from evaluation.wider_face.evaluate import ROOT, evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/facexlib_retinaface/wider_face-ascend910b",
    )
    args = parser.parse_args()
    evaluate(
        args.output_dir,
        ROOT / "tianyi/platforms/Ascend_910B/facexlib_retinaface/run.sh",
    )
