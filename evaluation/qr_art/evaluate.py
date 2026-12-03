"""Prepare, generate and score a QR-art evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SD21 = "qrcode_controlnet_sd21"
SD15 = "qrcode_controlnet_sd15"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(SD21, SD15), default=SD21)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / args.model / "qr_art").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-qr-art",
            "python",
            "-m",
            "evaluation.qr_art.prepare",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    infer = ROOT / "tianyi/models" / args.model / "run.sh"
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.qr_art.score",
            *(["--fixed-postprocess"] if args.model == SD15 else []),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
