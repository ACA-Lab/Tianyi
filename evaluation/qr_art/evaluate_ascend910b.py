"""Measure QR payload recovery for SD 1.5 ControlNet on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SD15 = "qrcode_controlnet_sd15"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / SD15 / "qr_art"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/qr-art:/opt/sd15",
    }
    runner = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    infer = ROOT / "tianyi/platforms/Ascend_910B" / SD15 / "run.sh"
    subprocess.run(
        [*runner, "evaluation.qr_art.prepare", "--model", SD15], env=env, check=True
    )
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [*runner, "evaluation.qr_art.score", "--fixed-postprocess"], env=env, check=True
    )


if __name__ == "__main__":
    main()
