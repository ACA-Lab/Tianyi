"""Edit a video with Kiwi-Edit 5B."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import interpolate

from tianyi.models.kiwi_edit_5b.video import decode_video


def source_frames(path, frame_limit, max_pixels):
    video, fps = decode_video(path)
    count = min(len(video), frame_limit)
    if count < 1:
        raise ValueError(f"No source frames available in {path}")
    video = video[: (count - 1) // 4 * 4 + 1]
    height, width = video.shape[1:3]
    scale = min(1.0, (max_pixels / (height * width)) ** 0.5)
    size = (int(height * scale) // 16 * 16, int(width * scale) // 16 * 16)
    if size != (height, width):
        video = (
            interpolate(
                video.permute(0, 3, 1, 2).float(),
                size=size,
                mode="bilinear",
                align_corners=False,
            )
            .byte()
            .permute(0, 2, 3, 1)
        )
    return [Image.fromarray(frame.numpy()) for frame in video], fps


def save_video(frames, output, fps, ffmpeg="ffmpeg"):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work:
        directory = Path(work)
        for index, frame in enumerate(frames):
            frame.convert("RGB").save(directory / f"{index:05d}.png")
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                directory / "%05d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                output,
            ],
            check=True,
        )


def load_cuda(model):
    torch.backends.cuda.matmul.allow_tf32 = False
    return DiffusionPipeline.from_pretrained(
        model,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda:0", dtype=torch.bfloat16)


def main(load_pipeline=load_cuda, ffmpeg="ffmpeg"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frame-limit", type=int, default=81)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.prompt is None or args.output is None:
            parser.error("--video requires --prompt and --output")
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(snapshot_download(**config["checkpoint"]))
    for row in requests:
        frames, fps = source_frames(
            row["video"], row["frame_limit"], config["max_pixels"]
        )
        width, height = frames[0].size
        edited = pipe(
            prompt=row["prompt"],
            source_video=frames,
            ref_image=None,
            height=height,
            width=width,
            num_frames=len(frames),
            seed=row["seed"],
            **config["sampling"],
        )
        save_video(edited, Path(row["output"]), fps, ffmpeg)


if __name__ == "__main__":
    main()
