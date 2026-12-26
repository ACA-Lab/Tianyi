"""Evaluate SeedVR2 4× on the NASA ISS075 photos with C500."""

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
        args.output_dir or ROOT / "outputs" / args.model / "nasa_iss075_sr_muxic500"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid",
    }
    system_python = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
    ]
    subprocess.run(
        [*system_python, "evaluation.nasa_iss075_sr.data"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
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
