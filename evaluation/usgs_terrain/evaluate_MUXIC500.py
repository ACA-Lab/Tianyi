"""Compare Terra-4M heightmaps on C500 with the USGS 3DEP references."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.usgs_terrain.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/terra_4m/usgs_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/terra_4m/run.sh",
                "--count",
                "100",
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/usgs-terrain:/opt/tianyi/wam"
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "12"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.usgs_terrain.score",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
