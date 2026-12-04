"""Generate and score the LTX-2 city clip used for depth-control evaluation."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx2_depth_control")
    )
    parser.add_argument(
        "--guides", type=Path, help="Use existing guide_000.png through guide_032.png"
    )
    parser.add_argument(
        "--prediction", type=Path, help="Score an existing MP4 with --guides"
    )
    args = parser.parse_args()
    if args.prediction and not args.guides:
        parser.error("--prediction requires its original --guides")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    if args.guides:
        guides = output / "guides"
        if guides.resolve() != args.guides.resolve():
            guides.mkdir(exist_ok=True)
            for index in range(fixture["frames"]):
                name = f"guide_{index:03d}.png"
                shutil.copyfile(args.guides / name, guides / name)
    else:
        subprocess.run(
            [
                launcher,
                "a100-cu124-depthcrafter",
                "python",
                "-m",
                "evaluation.ltx_depth_alignment._prepare",
            ],
            env=env,
            check=True,
        )

    video = output / "generated.mp4"
    if args.prediction:
        if video.resolve() != args.prediction.resolve():
            shutil.copyfile(args.prediction, video)
    else:
        subprocess.run(
            [
                ROOT / "tianyi/models/ltx2_depth_control/run.sh",
                "--guides",
                "/outputs/guides",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.ltx_depth_alignment._score",
            "/outputs/generated.mp4",
            "/outputs/guides",
            "/outputs/score.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
