"""Run the LTX-2 19B pose-control evaluation on the author's 33-frame clip."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


A100 = ROOT / "scripts/run_a100.sh"


def main(
    *,
    model=None,
    prepare=(A100, "a100-cu124-davis-pose", "python"),
    infer=ROOT / "tianyi/models/ltx2_pose_control/run.sh",
    score=(
        A100,
        "a100-cu117-openpose",
        "/opt/vbench/bin/python",
        "-m",
        "evaluation.ltx_pose_alignment.score",
    ),
    output_dir=Path("outputs/ltx2_pose_control"),
):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is not None:
        parser.add_argument("--model", choices=[model], default=model)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    if not args.score_only:
        subprocess.run(
            [*prepare, "-m", "evaluation.ltx_pose_alignment.prepare"],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                infer,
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

    subprocess.run(score, check=True, env=env)


if __name__ == "__main__":
    main()
