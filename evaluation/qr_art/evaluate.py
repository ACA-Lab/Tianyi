"""Prepare, generate and score the 100-sample QR-art benchmark."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/qrcode_controlnet_sd21/qr_art",
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [launcher, "a100-cu124-qr-art", "python", "-m", "evaluation.qr_art.prepare"],
        env=env,
        check=True,
    )
    infer = ROOT / "tianyi/models/qrcode_controlnet_sd21/run.sh"
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [launcher, "a100-cu124-py310", "python", "-m", "evaluation.qr_art.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
