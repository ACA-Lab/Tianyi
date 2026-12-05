"""Evaluate MotionStreamer using the fixed HumanML3D TMR-15 pool."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("motionstreamer",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    base = args.output_dir or ROOT / "outputs" / args.model
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str((base / "humanml3d-tmr15-mlu590").resolve()),
    }
    cpu = [ROOT / "scripts/run_mlu590.sh", "--motionstreamer-cpu", "-m"]
    model = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*cpu, "evaluation.humanml3d_tmr._data"], check=True, env=env)
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*cpu, "evaluation.humanml3d_tmr._score"], check=True, env=env)


if __name__ == "__main__":
    main()
