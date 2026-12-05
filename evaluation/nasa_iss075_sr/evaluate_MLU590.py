"""Run the ten NASA ISS075 paired 4× super-resolution cases on MLU590."""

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

    output = args.output_dir or ROOT / "outputs" / args.model / "nasa_iss075_sr_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    cpu = [ROOT / "scripts/run_mlu590.sh", "--cpu-image-metrics", "-m"]
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*cpu, "evaluation.nasa_iss075_sr.data"], env=env, check=True)
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([*cpu, "evaluation.nasa_iss075_sr.score"], env=env, check=True)


if __name__ == "__main__":
    main()
