"""Score KDTalker on the synthetic portrait and LibriSpeech clip."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.kdtalker_vbench.evaluate import PROMPT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kdtalker/vbench-muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [runner, "--cpu", "-m", "evaluation.kdtalker_vbench._prepare_MUXIC500"],
            env={
                **env,
                "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/reactivegwm:/opt/tianyi/humo/deps",
            },
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/kdtalker/run.sh",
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
