"""Generate one synthetic G-buffer clip on C500 and score it with VBench."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.game_editing.evaluate import PROMPT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/game_editing"
    )
    output = parser.parse_args().output_dir.resolve()
    runner = ROOT / "scripts/run_muxic500.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.game_editing.evaluate",
            "--prepare-only",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/game_editing/run.sh",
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
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--device",
            "cpu",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "81",
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
