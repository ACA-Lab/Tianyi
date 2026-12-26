"""Evaluate Hunyuan3D-1 Standard on ten registered GSO objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = (
    "/opt/tianyi/hunyuan3d1:/opt/tianyi/hunyuan3d1/deps:/opt/tianyi/diffusers-0.35:"
    "/opt/tianyi/transformers-4.57:/opt/tianyi/openlrm/deps:/opt/tianyi/triposf/deps:"
    "/opt/tianyi/triplanegaussian/deps:/opt/tianyi/lucidfusion/deps"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("hunyuan3d_1",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso_hunyuan3d_1"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_hunyuan3d_1.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": MODEL_PATHS,
            "PYTORCH_ENABLE_SAME_RAND_A100": "1",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
