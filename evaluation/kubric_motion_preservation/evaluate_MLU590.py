"""Run LTX-2.3 3DREAL on the 15 frozen Kubric clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ltx23_3dreal",), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/kubric_motion_preservation-mlu590"),
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--vbench-cpu",
        "-m",
        "evaluation.kubric_motion_preservation._benchmark",
    ]
    subprocess.run([*benchmark, "prepare", "/outputs"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
