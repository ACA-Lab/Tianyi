"""Evaluate the SeedVR2 7B video upscaler on REDS validation sequence 027."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("/outputs")
VIDEO = "input_seq027"
MODULE = "evaluation.reds_seedvr.evaluate_MUXIC500"


def prepare(output, frames):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            "24",
            "-c:v",
            "png",
            "-i",
            "pipe:0",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "gbrp",
            str(output / f"{VIDEO}.mkv"),
        ],
        input=b"".join(frame.read_bytes() for frame in frames),
        check=True,
    )


def score(output, references):
    from evaluation.reds_seedvr.score import score_sequence

    folder = output / VIDEO
    predictions = sorted(folder.glob("*.png"))
    summary = score_sequence(references, predictions, folder / "frames.jsonl")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/seedvr2_reds"
    )
    parser.add_argument("--phase", choices=("prepare", "score"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase:
        from evaluation.reds_seedvr.data import frame_paths

        if args.phase == "prepare":
            prepare(OUTPUT, frame_paths("input"))
        else:
            score(OUTPUT, frame_paths("reference"))
        return

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [runner, "--cpu", "-m", MODULE, "--phase", "prepare"], check=True, env=env
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/seedvr2_comfy/run.sh",
            "--video",
            OUTPUT / f"{VIDEO}.mkv",
            "--output-dir",
            OUTPUT,
        ],
        check=True,
        env=env,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/seedvr2-comfy/video:/opt/tianyi/clean-fid"
    )
    subprocess.run(
        [runner, "--cpu", "-m", MODULE, "--phase", "score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
