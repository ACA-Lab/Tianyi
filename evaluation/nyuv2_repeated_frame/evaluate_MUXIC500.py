"""Score the fixed repeated NYUv2 frame with MonST3R on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("monst3r",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/monst3r/nyuv2_repeated_frame")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.nyuv2_repeated_frame.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/monst3r:/opt/tianyi/da3",
        },
    )


if __name__ == "__main__":
    main()
