"""Score LGM on the fixed GSO held-out views with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lgm",), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gso_lgm"))
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_lgm.evaluate",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/lgm:/opt/tianyi/lgm/deps:/opt/tianyi/lucidfusion/deps"
            ),
        },
    )


if __name__ == "__main__":
    main()
