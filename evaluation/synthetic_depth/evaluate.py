"""Generate and score the full 15-scene SDXL depth benchmark."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "t2i_adapter_zoe_sdxl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs") / MODEL / "synthetic_depth15"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    benchmark = [launcher, "a100-cu124-py310", "python", "-m"]
    inference = ROOT / "tianyi/models" / MODEL / "run.sh"
    subprocess.run(
        [*benchmark, "evaluation.synthetic_depth.prepare"], check=True, env=env
    )
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [*benchmark, "evaluation.synthetic_depth.score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
