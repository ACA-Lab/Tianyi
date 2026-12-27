"""Evaluate Stream-DiffVSR on three SPMCS clips using one Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("stream_diffvsr",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "spmcs"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/sam:/opt/comfy-qwen",
    }
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    subprocess.run(
        [*launcher, "-m", "evaluation.spmcs_stream_diffvsr.prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh",
            "--input",
            "/outputs/input",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *launcher,
            "--bash",
            "-c",
            "export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2\n"
            "exec python -m evaluation.spmcs_stream_diffvsr.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
