"""Score Human3R on the TUM RGB-D walking_xyz sequence with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HUMAN3R = "/opt/tianyi/human3r"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("human3r",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/human3r/tum_walking")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.tum_walking.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                f"{HUMAN3R}:{HUMAN3R}/src:{HUMAN3R}/deps:/opt/tianyi/da3"
                ":/opt/tianyi/qwen-edit-sdpa"
            ),
        },
    )


if __name__ == "__main__":
    main()
