"""Evaluate bounding-box-conditioned Hunyuan3D-Omni on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("hunyuan3d_omni",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "hy3d_omni_bbox_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/hunyuan3d-omni:/opt/tianyi/hunyuan3d-omni/deps:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/hunyuan3d2/deps",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.hy3d_omni_bbox.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--platform",
            "MUXI_C500",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
