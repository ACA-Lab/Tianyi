"""Generate and score the 100 COCO-derived lineart conditions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/promeai_flux_lineart_controlnet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "coco_pidinet100",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-pidinet",
        "python",
        "-m",
        "evaluation.coco_pidinet_lineart._benchmark",
    ]
    subprocess.run([*benchmark, "prepare"], check=True, env=env)
    if args.prepare_only:
        return
    subprocess.run(
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
