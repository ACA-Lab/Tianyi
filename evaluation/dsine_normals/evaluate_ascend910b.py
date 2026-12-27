"""Evaluate Ascend 910B DSINE normals on 100 NYUv2 test frames."""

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

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "nyuv2-normals-ascend910b"
    )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "--bash",
            "/workspace/tianyi/models/dsine/author_source.sh",
            "python",
            "-m",
            "evaluation.dsine_normals._score_ascend910b",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/dsine:/opt/wan",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
