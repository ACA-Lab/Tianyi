"""Replay the single-scene SpatialGen image-to-scene evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENE = "scene_00000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/spatialgen/nvs"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [ROOT / "scripts/run_a100.sh", "a100-cu124-py310-cpu", "python", "-m"]
    subprocess.run([*cpu, "evaluation.spatialgen_nvs.prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/models/spatialgen_1_0/run.sh",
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
