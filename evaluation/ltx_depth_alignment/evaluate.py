"""Generate and score the LTX-2 city clip used for depth-control evaluation."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


A100 = ROOT / "scripts/run_a100.sh"


def main(
    *,
    model=None,
    prepare=(
        A100,
        "a100-cu124-depthcrafter",
        "python",
        "-m",
        "evaluation.ltx_depth_alignment._prepare",
    ),
    infer=ROOT / "tianyi/models/ltx2_depth_control/run.sh",
    score=(A100, "a100-cu124-py310-cpu", "python"),
    output_dir=Path("outputs/ltx2_depth_control"),
):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is not None:
        parser.add_argument("--model", choices=[model], default=model)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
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
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    if args.guides:
        guides = output / "guides"
        if guides.resolve() != args.guides.resolve():
            guides.mkdir(exist_ok=True)
            for index in range(fixture["frames"]):
                name = f"guide_{index:03d}.png"
                shutil.copyfile(args.guides / name, guides / name)
    else:
        subprocess.run(prepare, env=env, check=True)

    video = output / "generated.mp4"
    if args.prediction:
        if video.resolve() != args.prediction.resolve():
            shutil.copyfile(args.prediction, video)
    else:
        subprocess.run(
            [
                infer,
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
            *score,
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
