"""Generate WSI patches on Ascend 910B and compute FID and KID on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.a100_shards import run_shards
from evaluation.wsi_crc_fid.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/wsi_crc_fid_ascend910b"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        runner = ROOT / "tianyi/platforms/Ascend_910B/wsi_generator/run.sh"
        run_shards(runner, env, COUNT, device_key="NPU_ID")
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.wsi_crc_fid.score",
            "--device",
            "cpu",
        ],
        env={**env, "NPU_ID": env.get("NPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
