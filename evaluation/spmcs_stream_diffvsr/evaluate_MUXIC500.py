"""Evaluate Stream-DiffVSR on the frozen SPMCS clips on MetaX C500."""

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
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.spmcs_stream_diffvsr.prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/stream_diffvsr/run.sh",
            "--input",
            "/outputs/input",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.spmcs_stream_diffvsr.score"],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/stream-diffvsr/deps"},
        check=True,
    )


if __name__ == "__main__":
    main()
