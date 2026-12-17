"""Evaluate ControlNet Hands on 100 synthetic hand poses with MediaPipe."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["controlnet_hands"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs/MLU_590") / args.model / "hands_pose100"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [ROOT / "scripts/run_mlu590.sh", "--handpose", "-m"]
    inference = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [*benchmark, "evaluation.hands_pose100.dataset"], check=True, env=env
    )
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "evaluation.hands_pose100._score"], check=True, env=env)

    metrics = json.loads((output / "mediapipe_hand_pose_metrics.json").read_text())
    print(f"Finger-state accuracy: {metrics['finger_state_accuracy']:.6f}")


if __name__ == "__main__":
    main()
