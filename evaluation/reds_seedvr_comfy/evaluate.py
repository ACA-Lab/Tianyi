"""Run the SeedVR2 standalone upscaler on all 100 frames of REDS validation 027."""

import argparse
import json
import subprocess
from pathlib import Path

from evaluation.reds_seedvr.data import frame_paths
from evaluation.reds_seedvr.score import score_sequence
from tianyi.models.seedvr2_comfy.infer import upscale_video


def make_input_video(frames, video):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            "24",
            "-i",
            frames[0].parent / "%08d.png",
            "-frames:v",
            str(len(frames)),
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-coder",
            "1",
            "-context",
            "1",
            "-g",
            "1",
            "-pix_fmt",
            "gbrp",
            video,
        ],
        check=True,
    )


def main(upscale=upscale_video):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/seedvr2_comfy_reds")
    )
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    video = output / "input_seq027.mkv"
    make_input_video(frame_paths("input"), video)
    generated = upscale(video, output, resolution=720, seed=42)
    references = frame_paths("reference")
    predictions = sorted(generated.glob("*.png"))
    summary = score_sequence(references, predictions, output / "frames.jsonl")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
