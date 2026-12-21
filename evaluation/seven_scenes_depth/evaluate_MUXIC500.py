"""Evaluate relative depth on 7-Scenes Chess sequence 03 on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = {
    "loger": "/opt/tianyi/loger:/opt/tianyi/mapanything/deps",
    "stream3r": "/opt/tianyi/stream3r",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_PATHS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "seven_scenes_depth_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": MODEL_PATHS[args.model],
    }
    if args.model == "loger":
        env["DISABLE_PYTORCH_USE_FLASHATTN"] = "1"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.seven_scenes_depth.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
