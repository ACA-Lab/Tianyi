"""Evaluate LTX-2 19B pose alignment on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/run_muxic500.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx2_pose_control")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
        prepare_env = {
            **env,
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/davis-pose:/opt/tianyi/fashn-vton/deps"
                ":/opt/tianyi/davis-pose/deps:/opt/tianyi/av-17.1"
            ),
        }
        subprocess.run(
            [LAUNCHER, "--cpu", "-m", "evaluation.ltx_pose_alignment.prepare"],
            check=True,
            env=prepare_env,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/ltx2_pose_control/run.sh",
                "--guide-dir",
                "/outputs/guide",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )

    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/annotators-openpose:/opt/tianyi/fashn-vton/deps"
    )
    subprocess.run(
        [LAUNCHER, "--cpu", "-m", "evaluation.ltx_pose_alignment.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
