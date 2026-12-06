"""Evaluate MASt3R poses on the 40 fixed CO3D pairs on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mast3r",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "co3d-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    cpu = [
        ROOT / "scripts/run_mlu590.sh",
        "--mast3r-data",
        "-m",
        "evaluation.mast3r_co3d.evaluate",
        "--output-dir",
        "/outputs",
        "--stage",
    ]
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
            "--output",
            "/outputs/poses.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
