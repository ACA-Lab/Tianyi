"""Run the single-clip X-Dance pose diagnostic on one C500."""

import os
import subprocess
from pathlib import Path

from evaluation.xdance_pose.evaluate import OUTPUT, download
from tianyi.models.wan22_animate.infer import PREPROCESS, SOURCE


def main():
    root = Path(__file__).resolve().parents[2]
    output = Path(os.environ.get("TIANYI_OUTPUT_DIR", root / "outputs")) / OUTPUT.name
    output.mkdir(parents=True, exist_ok=True)
    download(output)
    cpu = [
        "bash",
        str(root / "scripts/run_muxic500.sh"),
        "--cpu",
        "-m",
        "evaluation.xdance_pose.evaluate",
        "--stage",
    ]
    env = dict(os.environ, TIANYI_MUXI_PYTHONPATH=f"{SOURCE}/deps:{PREPROCESS}")
    subprocess.run([*cpu, "sample"], env=env, check=True)
    subprocess.run(
        [
            "bash",
            str(root / "tianyi/platforms/MUXI_C500/wan22_animate/run.sh"),
            "--image",
            str(OUTPUT / "reference.png"),
            "--driver",
            str(OUTPUT / "sample.mp4"),
            "--output",
            str(OUTPUT / "generated.mp4"),
            "--seed",
            "50",
            "--frames",
            "77",
            "--area",
            "640",
            "360",
            "--padding-rows",
            "8",
        ],
        check=True,
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
