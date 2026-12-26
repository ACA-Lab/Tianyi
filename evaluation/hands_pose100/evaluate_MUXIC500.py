"""Evaluate ControlNet Hands on the 100 frozen peace-sign controls."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.hands_pose100.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/controlnet_hands/muxic500"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu_env = {**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/handpose"}
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.hands_pose100.dataset"],
        env=cpu_env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/controlnet_hands/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.hands_pose100._score"],
        env=cpu_env,
        check=True,
    )


if __name__ == "__main__":
    main()
