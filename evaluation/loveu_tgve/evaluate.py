"""Run the 15-video LOVEU-TGVE edit and CLIP alignment evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = "a100-cu124-diffusers036-tr457"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="temporalnet_xl", choices=["temporalnet_xl"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or Path("outputs") / args.model / "loveu-tgve15"
    ).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        RUNTIME,
        "python",
        "-m",
        "evaluation.loveu_tgve._benchmark",
    ]
    model = ROOT / "tianyi/models" / args.model / "run.sh"
    subprocess.run([*benchmark, "prepare"], env=env, check=True)
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
