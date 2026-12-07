"""Evaluate MetaX C500 DSINE normals on 100 NYUv2 test frames."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("dsine",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "nyuv2-normals-muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "/workspace/tianyi/models/dsine/author_source.sh",
            "/usr/bin/python3",
            "-m",
            "evaluation.dsine_normals.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/dsine",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
