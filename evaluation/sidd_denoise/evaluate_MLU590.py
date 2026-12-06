"""Evaluate NAFNet on 50 noisy SIDD RGB blocks with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["nafnet_sidd_onnx"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "sidd50-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_mlu590.sh"
    launcher = ROOT / "tianyi/platforms/MLU_590/nafnet_sidd_onnx/run.sh"
    subprocess.run(
        [runner, "--nafnet", "-m", "evaluation.sidd_denoise._benchmark", "50"],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            runner,
            "--imgedit-fa2",
            "-m",
            "evaluation.imgedit._judge_MLU590",
            "--slow-processor",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
