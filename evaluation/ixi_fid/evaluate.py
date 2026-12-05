"""Generate T1 volumes and run the full IXI 2.5D FID evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.a100_shards import run_shards

ROOT = Path(__file__).resolve().parents[2]
COUNT = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["nv_generate_mr", "nv_generate_mr_brain"]
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    if not args.score_only:
        subprocess.run([launcher, "a100-cu124-nv-generate", "--build-only"], check=True)
        run_shards(ROOT / "tianyi/models" / args.model / "run.sh", env, COUNT)
    subprocess.run(
        [
            launcher,
            "a100-cu124-nv-generate",
            "python",
            "-m",
            "evaluation.ixi_fid.score",
        ],
        env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
