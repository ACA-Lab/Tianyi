"""Restore and score all 30 REDS validation sequences on Ascend 910B."""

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
    output = args.output_dir or ROOT / "outputs" / args.model / "reds_ascend910b"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [ROOT / "scripts/run_ascend910b.sh", "-m"]
    runner = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run([*benchmark, "evaluation.reds_swiftvr.prepare"], check=True, env=env)
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "evaluation.reds_swiftvr.score"], check=True, env=env)


if __name__ == "__main__":
    main()
