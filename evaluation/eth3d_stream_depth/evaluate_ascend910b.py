"""Score a single 15-view StreamVGGT sequence on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("streamvggt",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "eth3d-stream-ascend910b"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.eth3d_stream_depth.score import main; "
            "from tianyi.platforms.Ascend_910B.streamvggt.infer import load_model; "
            "main(load_model)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/streamvggt/src",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
