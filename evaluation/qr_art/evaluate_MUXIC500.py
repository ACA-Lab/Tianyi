"""Measure QR payload recovery for SD 1.5 and SD 2.1 ControlNet on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SD15 = "qrcode_controlnet_sd15"
SD21 = "qrcode_controlnet_sd21"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(SD15, SD21), default=SD15)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "qr_art_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/qr-art",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    infer = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [*cpu, "evaluation.qr_art.prepare", "--model", args.model], env=env, check=True
    )
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    score = [*cpu, "evaluation.qr_art.score"]
    if args.model == SD15:
        score.append("--fixed-postprocess")
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
