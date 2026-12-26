"""Score the MTVCraft author example on the ten VBench video dimensions."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.mtvcraft_vbench.evaluate import PROMPT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/mtvcraft/vbench-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--cpu",
                "--bash",
                "-c",
                'export PATH="/opt/tianyi/ffmpeg44/bin:$PATH"; exec python3 -B "$@"',
                "mtvcraft-prepare",
                "-m",
                "evaluation.mtvcraft_vbench.evaluate",
                "--prepare-only",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/mtvcraft/run.sh",
                "--speech",
                "/outputs/speech.wav",
                "--silence",
                "/outputs/silence.wav",
                "--prompt",
                PROMPT,
                "--seed",
                "188",
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "51",
            "--device",
            "cpu",
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
