"""Evaluate StereoPilot on the 15 paired Virtual KITTI 2 clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORE = "evaluation.stereopilot_vkitti2.evaluate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / "stereopilot"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    score_env = {
        **env,
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/anyflow/deps:/opt/tianyi/clean-fid:"
            "/opt/tianyi/facexlib-retinaface/deps"
        ),
    }
    score = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m", SCORE]
    if not args.score_only:
        subprocess.run([*score, "--prepare-only"], env=score_env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/stereopilot/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(score, env=score_env, check=True)


if __name__ == "__main__":
    main()
