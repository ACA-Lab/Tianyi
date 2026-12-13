"""Relight the synthetic game scene and score its ten VBench dimensions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/run_mlu590.sh"


def main():
    from evaluation.game_editing.evaluate import PROMPT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["game_editing"])
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/game_editing"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            LAUNCHER,
            "--game-editing-inputs",
            "-m",
            "evaluation.game_editing.evaluate",
            "--prepare-only",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    if args.prepare_only:
        return
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/game_editing/run.sh",
            "--condition",
            "/outputs/gbuffers",
            "--prompt",
            PROMPT,
            "--output",
            "/outputs/generated.mp4",
            "--seed",
            "0",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            LAUNCHER,
            "--vbench-t2v-four-threads",
            "-m",
            "evaluation.vbench_t2v.score_clip_MLU590",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "81",
            "--device",
            "mlu:0",
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
