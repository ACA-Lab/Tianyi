"""Evaluate VFusion3D on five Google Scanned Objects using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("vfusion3d", "jade_vfusion3d"), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or Path("outputs") / args.model / "gso5"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/shape-vqvae"
        ":/opt/tianyi/openlrm/deps:/opt/tianyi/michelangelo/deps:/opt/tianyi/lucidfusion/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_vfusion.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
