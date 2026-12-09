"""Score LTX spatial upscaling on the 15 DAVIS validation windows on C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ltxv_spatial_upscaler",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/davis_spatial_upscale")
    )
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/diffusers-0.36:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/wam"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.davis_spatial_upscale.score",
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
