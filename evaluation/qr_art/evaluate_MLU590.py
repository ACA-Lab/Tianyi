"""Generate and score QR art with Stable Diffusion 1.5 or 2.1 on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SD21 = "qrcode_controlnet_sd21"
SD15 = "qrcode_controlnet_sd15"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(SD15, SD21), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / args.model / "qr_art").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runtime = [ROOT / "scripts/run_mlu590.sh", "--qr-art", "-m"]
    infer = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [*runtime, "evaluation.qr_art.prepare", "--model", args.model],
        env=env,
        check=True,
    )
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    score = [*runtime, "evaluation.qr_art.score"]
    if args.model == SD15:
        score.append("--fixed-postprocess")
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
