"""Run the SeedVR2 paired 4× super-resolution test on ten NASA/JSC ISS075 photos."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["seedvr2_1p4b"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "nasa_iss075_sr"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    system_python = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124",
        "/usr/bin/python3",
        "-m",
    ]
    subprocess.run(
        [*system_python, "evaluation.nasa_iss075_sr.data"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/models" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*system_python, "evaluation.nasa_iss075_sr.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
