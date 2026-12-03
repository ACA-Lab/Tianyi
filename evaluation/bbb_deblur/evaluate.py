"""Run the frozen Big Buck Bunny synthetic-defocus diagnostic."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_deblur/bbb"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = [ROOT / "scripts/run_a100.sh", "a100-cu124-ltx23-deblur", "python", "-m"]
    subprocess.run([*launch, "evaluation.bbb_deblur.prepare"], check=True, env=env)
    subprocess.run(
        [
            ROOT / "tianyi/models/ltx23_deblur/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        check=True,
        env=env,
    )
    subprocess.run([*launch, "evaluation.bbb_deblur.score"], check=True, env=env)


if __name__ == "__main__":
    main()
