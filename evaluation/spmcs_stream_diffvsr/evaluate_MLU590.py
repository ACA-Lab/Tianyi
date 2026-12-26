"""Evaluate Stream-DiffVSR on three SPMCS ×4 sequences on MLU590."""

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
    output = args.output_dir or ROOT / "outputs" / args.model / "spmcs-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    evaluate = [ROOT / "scripts/run_mlu590.sh", "--stream-diffvsr", "-m"]
    subprocess.run(
        [*evaluate, "evaluation.spmcs_stream_diffvsr.prepare"], check=True, env=env
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/stream_diffvsr/run.sh",
            "--input",
            "/outputs/input",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [*evaluate, "evaluation.spmcs_stream_diffvsr.score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
