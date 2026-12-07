"""Generate and score the SD 1.5 QR fixtures on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qrcode_controlnet_sd15"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL,), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / MODEL / "qr_art").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runtime = [ROOT / "scripts/run_mlu590.sh", "--qr-art", "-m"]
    infer = ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh"
    subprocess.run(
        [*runtime, "evaluation.qr_art.prepare", "--model", MODEL], env=env, check=True
    )
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [*runtime, "evaluation.qr_art.score", "--fixed-postprocess"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
