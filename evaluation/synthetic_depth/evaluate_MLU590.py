"""Generate and score the 15 synthetic depth scenes on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["t2i_adapter_zoe_sdxl", "sdxl_zoe_depth_controlnet"],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or Path("outputs/MLU_590") / args.model / "synthetic_depth15"
    )
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [ROOT / "scripts/run_mlu590.sh", "--diffusers036-no-tf32", "-m"]
    inference = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    zoe = args.model == "sdxl_zoe_depth_controlnet"
    prepare = "prepare_zoe_MLU590" if zoe else "prepare"
    score = [*benchmark, "evaluation.synthetic_depth.score_MLU590"]
    if zoe:
        score.append("--zoe")
    subprocess.run(
        [*benchmark, f"evaluation.synthetic_depth.{prepare}"], check=True, env=env
    )
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(score, check=True, env=env)


if __name__ == "__main__":
    main()
