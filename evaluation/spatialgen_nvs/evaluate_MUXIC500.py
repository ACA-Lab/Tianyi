"""Measure SpatialGen PSNR on 15 target views of the selected scene."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.spatialgen_nvs.evaluate import ROOT, SCENE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/spatialgen/nvs"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    subprocess.run([*cpu, "evaluation.spatialgen_nvs.prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/spatialgen_1_0/run.sh",
            "--scene",
            f"/outputs/dataset/{SCENE}",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *cpu,
            "evaluation.spatialgen_nvs.score",
            "--grids",
            f"/outputs/spatialgen/i2s/val/{SCENE}/round_0",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
