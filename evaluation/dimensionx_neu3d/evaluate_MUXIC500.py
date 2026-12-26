"""Evaluate the DimensionX orbit-left clip on the Neu3D coffee-martini scene."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.dimensionx_neu3d.evaluate import PROTOCOL, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/dimensionx/neu3d_c500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.dimensionx_neu3d.prepare"],
        check=True,
        env=env,
    )
    if not args.score_only:
        config = json.loads(PROTOCOL.read_text())
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/dimensionx/run.sh",
                "--image",
                f"/outputs/inputs/{config['input']}",
                "--prompt",
                config["prompt"],
                "--seed",
                str(config["seed"]),
                "--num-frames",
                str(config["num_frames"]),
                "--steps",
                str(config["num_inference_steps"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/vace-preview"
    subprocess.run(
        [runner, "-m", "evaluation.dimensionx_neu3d.score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
