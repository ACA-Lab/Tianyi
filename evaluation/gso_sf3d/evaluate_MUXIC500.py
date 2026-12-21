"""Score ten Stable Fast 3D reconstructions from Google Scanned Objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = (
    "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/stable-fast-3d:/opt/tianyi/stable-fast-3d/deps:"
    "/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:/opt/tianyi/lucidfusion/deps"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("stable_fast_3d",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso_sf3d_muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_sf3d.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": MODEL_PATHS,
        },
        check=True,
    )


if __name__ == "__main__":
    main()
