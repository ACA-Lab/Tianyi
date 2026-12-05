"""Reproduce the SHARP CUDA companion score on DTU scan103 views 15 and 23."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name("protocol.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sharp_coreml_cuda/dtu"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"

    subprocess.run(
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.sharp_dtu.prepare",
        ],
        check=True,
        env=env,
    )
    if not args.score_only:
        source = json.loads(PROTOCOL.read_text())["source"]
        camera = (output / "dataset" / source["camera"]).read_text().splitlines()
        focal = 4 * float(camera[camera.index("intrinsic") + 1].split()[0])
        subprocess.run(
            [
                ROOT / "tianyi/models/sharp_coreml_cuda/run.sh",
                "--image",
                f"/outputs/dataset/{source['image']}",
                "--focal-pixels",
                str(focal),
                "--output",
                "/outputs/source.ply",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [launcher, "a100-cu124-sharp", "python", "-m", "evaluation.sharp_dtu.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
