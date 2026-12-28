"""Measure SpatialGen PSNR on the 15 target views of scene_00000."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.spatialgen_nvs.evaluate import ROOT, SCENE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/spatialgen/nvs_ascend910b"
    )
    output = parser.parse_args().output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_ascend910b.sh"
    model = ROOT / "tianyi/platforms/Ascend_910B/spatialgen_1_0/run.sh"
    subprocess.run(
        [runner, "-m", "evaluation.spatialgen_nvs.prepare"], env=env, check=True
    )
    subprocess.run([model, "--scene", f"/outputs/dataset/{SCENE}"], env=env, check=True)
    subprocess.run(
        [
            runner,
            "-m",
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
