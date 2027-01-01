"""Score KDTalker on the synthetic id0888 portrait and LibriSpeech clip."""

import argparse
import os
import subprocess
from pathlib import Path

if __package__:
    from ._prepare_MUXIC500 import prepare
else:
    from _prepare_MUXIC500 import prepare

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "Audio-driven talking-head video of a man speaking, generated from "
    "the author demo portrait and driving audio."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kdtalker/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output)
        subprocess.run(
            [
                ROOT / "tianyi/models/kdtalker/run.sh",
                "--portrait",
                "/outputs/portrait.png",
                "--audio",
                "/outputs/driving.wav",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "200",
            "--device",
            "cpu",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
