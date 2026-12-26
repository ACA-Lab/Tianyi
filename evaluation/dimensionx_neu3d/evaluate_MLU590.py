"""Generate and score the DimensionX Neu3D coffee-martini diagnostic clip."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name("protocol.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["dimensionx"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/dimensionx/neu3d"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_mlu590.sh"
    subprocess.run(
        [
            launcher,
            "--dimensionx-score",
            "-m",
            "evaluation.dimensionx_neu3d.prepare_MLU590",
        ],
        check=True,
        env=env,
    )
    if not args.score_only:
        config = json.loads(PROTOCOL.read_text())
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/dimensionx/run.sh",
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
    subprocess.run(
        [
            launcher,
            "--dimensionx-score",
            "-m",
            "evaluation.dimensionx_neu3d.score_MLU590",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
