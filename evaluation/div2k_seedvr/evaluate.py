"""Reconstruct 100 paired DIV2K crops with SeedVR2 and score RGB PSNR and SSIM."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "div2k_seedvr"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            config["evaluation_profile"],
            "python",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            "-m",
            "evaluation.div2k_seedvr.generate",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-portrait-sr",
            "python",
            "-m",
            "evaluation.div2k_seedvr.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
