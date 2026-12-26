"""Evaluate the SeedVR2 7B video upscaler on REDS validation sequence 027."""

import argparse
import json
import os
import shutil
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


def score(output, references, folder):
    from evaluation.reds_seedvr.score import score_sequence

    predictions = sorted(folder.glob("*.png"))
    summary = score_sequence(references, predictions, folder / "frames.jsonl")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("seedvr2_comfy", "seedvr2_7b"), default="seedvr2_comfy"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--phase", choices=("prepare", "score"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    standard = args.model == "seedvr2_7b"
    if args.phase:
        from evaluation.reds_seedvr.data import frame_paths

        if args.phase == "prepare":
            frames = frame_paths("input")
            if standard:
                folder = OUTPUT / "input"
                folder.mkdir(exist_ok=True)
                for frame in frames:
                    shutil.copyfile(frame, folder / frame.name)
            else:
                prepare(OUTPUT, frames)
        else:
            folder = OUTPUT / ("standard" if standard else VIDEO)
            score(OUTPUT, frame_paths("reference"), folder)
        return

    default = "seedvr2_7b/reds" if standard else "seedvr2_reds"
    output = args.output_dir or ROOT / "outputs" / default
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    evaluate = [runner, "--cpu", "-m", MODULE, "--model", args.model, "--phase"]
    subprocess.run([*evaluate, "prepare"], check=True, env=env)
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    if standard:
        inputs = ["--frames", OUTPUT / "input", "--output-dir", OUTPUT / "standard"]
    else:
        inputs = ["--video", OUTPUT / f"{VIDEO}.mkv", "--output-dir", OUTPUT]
    subprocess.run([launcher, *inputs], check=True, env=env)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/seedvr2-comfy/video:/opt/tianyi/clean-fid"
    )
    subprocess.run([*evaluate, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
