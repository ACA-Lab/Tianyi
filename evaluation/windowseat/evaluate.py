"""Run WindowSeat on Nature, Real20 and SIR2-500 using two A100 devices."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/windowseat/official"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    launcher = [ROOT / "scripts/run_a100.sh", "a100-cu124-windowseat", "python", "-m"]
    subprocess.run([*launcher, "evaluation.windowseat.prepare"], check=True, env=env)
    subprocess.run(
        [
            ROOT / "tianyi/models/windowseat/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        check=True,
        env=env,
    )
    subprocess.run([*launcher, "evaluation.windowseat.score"], check=True, env=env)


if __name__ == "__main__":
    main()
