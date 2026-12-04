"""Generate and score the 100 frozen ControlNet Hands fixtures."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/controlnet_hands"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launch,
            "a100-cu117-handpose-eval",
            "python",
            "-m",
            "evaluation.hands_pose100.dataset",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models/controlnet_hands/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launch,
            "a100-cu117-handpose-eval",
            "python",
            "-m",
            "evaluation.hands_pose100._score",
        ],
        env=env,
        check=True,
    )
    metrics = json.loads((output / "mediapipe_hand_pose_metrics.json").read_text())
    print(f"Finger-state accuracy: {metrics['finger_state_accuracy']:.6f}")


if __name__ == "__main__":
    main()
