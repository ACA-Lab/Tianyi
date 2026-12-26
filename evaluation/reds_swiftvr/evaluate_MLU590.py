"""Restore and score all 30 REDS validation sequences on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["swiftvr"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "reds_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [ROOT / "scripts/run_mlu590.sh", "--swiftvr", "-m"]
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*benchmark, "evaluation.reds_swiftvr.prepare"], check=True, env=env)
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "evaluation.reds_swiftvr.score"], check=True, env=env)


if __name__ == "__main__":
    main()
