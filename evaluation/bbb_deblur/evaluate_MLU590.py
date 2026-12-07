"""Run the Big Buck Bunny synthetic-defocus diagnostic on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ltx23_deblur",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_deblur/bbb-mlu590"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = [ROOT / "scripts/run_mlu590.sh", "--ltx-restoration", "-m"]

    subprocess.run([*launch, "evaluation.bbb_deblur.prepare"], check=True, env=env)
    subprocess.run(
        [
            ROOT / f"tianyi/platforms/MLU_590/{args.model}/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        check=True,
        env=env,
    )
    subprocess.run([*launch, "evaluation.bbb_deblur.score"], check=True, env=env)


if __name__ == "__main__":
    main()
