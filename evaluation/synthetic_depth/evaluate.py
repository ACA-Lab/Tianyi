"""Generate and score the full 15-scene SDXL depth benchmark."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = "t2i_adapter_zoe_sdxl"
CONTROLNET = "sdxl_zoe_depth_controlnet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(ADAPTER, CONTROLNET), default=ADAPTER)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or Path("outputs") / args.model / "synthetic_depth15"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    benchmark = [launcher, "a100-cu124-py310", "python", "-m"]
    inference = ROOT / "tianyi/models" / args.model / "run.sh"
    if args.model == CONTROLNET:
        prepare = [
            launcher,
            "a100-cu124-zoedepth",
            "python",
            "-m",
            "evaluation.synthetic_depth.prepare_zoe",
        ]
        score = [*benchmark, "evaluation.synthetic_depth.score", "--zoe"]
    else:
        prepare = [*benchmark, "evaluation.synthetic_depth.prepare"]
        score = [*benchmark, "evaluation.synthetic_depth.score"]
    subprocess.run(prepare, check=True, env=env)
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(score, check=True, env=env)


if __name__ == "__main__":
    main()
