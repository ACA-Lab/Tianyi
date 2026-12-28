"""Reproduce the synthetic G-buffer clip and run the ten VBench judges."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "A game scene under cold, pale winter light with falling snow, "
    "preserving scene geometry and materials."
)
SOURCES = {
    "albedo": "testsrc2=size=832x480:rate=16",
    "depth": "color=c=gray:s=832x480:r=16",
    "metallic": "color=c=0x202020:s=832x480:r=16",
    "normal": "color=c=0x8080ff:s=832x480:r=16",
    "roughness": "color=c=0x999999:s=832x480:r=16",
}


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, source in SOURCES.items():
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                source,
                "-frames:v",
                "81",
                "-threads",
                "15",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                directory / f"{name}.mp4",
            ],
            check=True,
        )


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/game_editing"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        if ascend:
            os.environ["PATH"] = "/opt/ffmpeg44/bin:" + os.environ["PATH"]
        prepare(args.output_dir / "gbuffers")
        return

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        runner = ROOT / "scripts/run_ascend910b.sh"
        prepare_cmd = [runner, "-m", "evaluation.game_editing.evaluate_ascend910b"]
        infer = ROOT / "tianyi/platforms/Ascend_910B/game_editing/run.sh"
        judge = [
            runner,
            "-m",
            "evaluation.vbench_t2v.score_clip_ascend910b",
            "--device",
            "cpu",
        ]
        judge_env = {**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/vbench:/opt/pixart"}
    else:
        runner = ROOT / "scripts/run_a100.sh"
        prepare_cmd = [
            runner,
            "a100-cu124-py310-ffmpeg44-cpu",
            "python",
            "-m",
            "evaluation.game_editing.evaluate",
        ]
        infer = ROOT / "tianyi/models/game_editing/run.sh"
        judge = [
            runner,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
        ]
        judge_env = env

    subprocess.run(
        [
            *prepare_cmd,
            "--prepare-only",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            infer,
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
            *judge,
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
        env=judge_env,
        check=True,
    )


if __name__ == "__main__":
    main()
