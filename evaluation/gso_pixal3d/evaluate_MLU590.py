"""Evaluate Pixal3D on the registered GSO Tableware Set view."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from evaluation.gso_pixal3d.evaluate import main as score
    from tianyi.platforms.MLU_590.pixal3d.infer import configure

    configure()
    score()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pixal3d",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pixal3d",
            "-c",
            "from evaluation.gso_pixal3d.evaluate_MLU590 import evaluate; evaluate()",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
