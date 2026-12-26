"""Evaluate MTVCraft on the archived single-speaker author example."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/mtvcraft/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--model", choices=["mtvcraft"], required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import sys

    sys.path.insert(0, str(ROOT))
    from evaluation.mtvcraft_vbench.evaluate import PROMPT

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_mlu590.sh"
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--mtvcraft-audio",
                "-m",
                "evaluation.mtvcraft_vbench.evaluate",
                "--prepare-only",
                "--output-dir",
                "/outputs",
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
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
            check=True,
            env=env,
        )
    subprocess.run(
        [
            runner,
            "--vbench-t2v",
            "-m",
            "evaluation.vbench_t2v.score_clip_MLU590",
            "--device",
            "mlu:0",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "51",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
