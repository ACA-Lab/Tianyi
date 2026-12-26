"""Evaluate the SHARP CUDA companion on the calibrated DTU pair on C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.sharp_dtu.evaluate import PROTOCOL, ROOT

ENVIRONMENT = (
    "/opt/tianyi/apple-sharp/src:/opt/tianyi/apple-sharp:/opt/tianyi/apple-sharp/deps"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/sharp_coreml_cuda/dtu-muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {
        **os.environ,
        "DISABLE_PYTORCH_USE_FLASHATTN": "1",
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": ENVIRONMENT,
    }
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.sharp_dtu.prepare"], env=env, check=True
    )
    if not args.score_only:
        source = json.loads(PROTOCOL.read_text())["source"]
        camera = (output / "dataset" / source["camera"]).read_text().splitlines()
        focal = 4 * float(camera[camera.index("intrinsic") + 1].split()[0])
        launcher = ROOT / "tianyi/platforms/MUXI_C500/sharp_coreml_cuda/run.sh"
        subprocess.run(
            [
                launcher,
                "--image",
                f"/outputs/dataset/{source['image']}",
                "--focal-pixels",
                str(focal),
                "--output",
                "/outputs/source.ply",
            ],
            env=env,
            check=True,
        )
    subprocess.run([runner, "-m", "evaluation.sharp_dtu.score"], env=env, check=True)


if __name__ == "__main__":
    main()
