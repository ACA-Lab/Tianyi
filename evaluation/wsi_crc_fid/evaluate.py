"""Generate the 10,000 WSI patches and run CRC-VAL-HE-7K FID and KID."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.a100_shards import run_shards

ROOT = Path(__file__).resolve().parents[2]
COUNT = 10000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wsi_crc_fid"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_a100.sh"
    if not args.score_only:
        subprocess.run([launcher, "a100-cu124-py310", "--build-only"], check=True)
        run_shards(ROOT / "tianyi/models/wsi_generator/run.sh", env, COUNT)
    subprocess.run(
        [
            launcher,
            "a100-cu124-pytorch-fid",
            "python",
            "-m",
            "evaluation.wsi_crc_fid.score",
        ],
        env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
