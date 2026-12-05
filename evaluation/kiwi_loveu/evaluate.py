"""Run Kiwi-Edit and the three LOVEU metrics on the 15 frozen source videos."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kiwi_edit_5b/loveu-tgve15")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-diffusers036-tr457",
        "python",
        "-m",
        "evaluation.kiwi_loveu._benchmark",
    ]
    subprocess.run([*benchmark, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/models/kiwi_edit_5b/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
