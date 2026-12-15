"""Generate and score 15 DAVIS pose-control clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx097_pose_control"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/davis_pose/muxic500")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_COMFY_ROOT": "/opt/tianyi/ltx097-pose",
        "PYTORCH_ENABLE_SAME_RAND_A100": "1",
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui"
            ":/opt/tianyi/davis-pose:/opt/tianyi/fashn-vton/deps:/opt/tianyi/davis-pose/deps"
        ),
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.davis_pose.score",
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
