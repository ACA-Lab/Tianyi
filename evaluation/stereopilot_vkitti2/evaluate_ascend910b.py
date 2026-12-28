"""Evaluate StereoPilot on 15 Virtual KITTI 2 stereo pairs."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs/stereopilot/vkitti2-ascend910b"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/wan",
    }
    launcher = ROOT / "scripts/run_ascend910b.sh"
    evaluate = "evaluation.stereopilot_vkitti2.evaluate"
    if not args.score_only:
        subprocess.run(
            [
                launcher,
                "--bash",
                "-c",
                f"PATH=/opt/ffmpeg44/bin:$PATH exec python -m {evaluate} --prepare-only",
            ],
            env=env,
            check=True,
        )
        runner = ROOT / "tianyi/platforms/Ascend_910B/stereopilot/run.sh"
        subprocess.run(
            [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    subprocess.run([launcher, "-m", evaluate], env=env, check=True)


if __name__ == "__main__":
    main()
