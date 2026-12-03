"""Evaluate Stream-DiffVSR on the frozen SPMCS x4 sequences."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/stream_diffvsr/spmcs"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [ROOT / "scripts/run_a100.sh", "a100-cu124-py310", "python", "-m"]
    subprocess.run(
        [*benchmark, "evaluation.spmcs_stream_diffvsr.prepare"], check=True, env=env
    )
    subprocess.run(
        [ROOT / "tianyi/models/stream_diffvsr/run.sh", "--input", "/outputs/input"],
        check=True,
        env=env,
    )
    subprocess.run(
        [*benchmark, "evaluation.spmcs_stream_diffvsr.score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
