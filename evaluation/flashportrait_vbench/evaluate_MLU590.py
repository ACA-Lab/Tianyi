"""Run the first FlashPortrait example on two MLU590s and score the output."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/run_mlu590.sh"


def main():
    from evaluation.flashportrait_vbench.evaluate import PROMPT, prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["flashportrait"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/flashportrait/vbench-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output, env, ffmpeg=[LAUNCHER, "--ffmpeg44"])
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/flashportrait/run.sh",
                "--reference",
                "/outputs/reference.png",
                "--driving",
                "/outputs/driving.mp4",
                "--prompt",
                PROMPT,
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            LAUNCHER,
            "--vbench-t2v-native-warp",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "48",
            "--device",
            "mlu:0",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
