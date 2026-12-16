"""Evaluate SDXL ZoeDepth ControlNet on the 15 synthetic scenes on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "sdxl_zoe_depth_controlnet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / MODEL / "synthetic_depth15"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    launcher = ROOT / "scripts/run_muxic500.sh"
    inference = ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh"
    subprocess.run(
        [launcher, "-m", "evaluation.synthetic_depth.prepare_zoe"],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/zoedepth/zoe:/opt/tianyi/zoedepth/deps",
        },
        check=True,
    )
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [launcher, "-m", "evaluation.synthetic_depth.score", "--zoe"],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
