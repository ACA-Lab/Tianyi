"""Edit video with the original Kiwi-Edit pipeline on MLU590."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import torch
import torch_mlu  # noqa: F401
from diffusers import DiffusionPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import interpolate
from torchvision.io import read_video


def source_frames(path, frame_limit, max_pixels):
    video, _, info = read_video(str(path), pts_unit="sec")
    count = min(len(video), frame_limit)
    if count < 1:
        raise ValueError(f"No source frames to use in {path}")
    video = video[: (count - 1) // 4 * 4 + 1]
    height, width = video.shape[1:3]
    scale = min(1.0, (max_pixels / (height * width)) ** 0.5)
    size = tuple(max(16, int(side * scale) // 16 * 16) for side in (height, width))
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
    fps = Fraction(info["video_fps"]).limit_denominator(100_000)
    return [Image.fromarray(frame.numpy()) for frame in video], fps


def save_video(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = frames[0].size
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with av.open(
            str(temporary), mode="w", options={"movflags": "+faststart"}
        ) as video:
            stream = video.add_stream(
                "libx264",
                rate=fps,
                options={
                    "preset": "medium",
                    "crf": "18",
                    "x264-params": "threads=15:lookahead-threads=2:sliced-threads=0",
                },
            )
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            for image in frames:
                for packet in stream.encode(
                    av.VideoFrame.from_image(image.convert("RGB"))
                ):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
        temporary.replace(path)


def edit(pipe, row, config):
    source, fps = source_frames(row["video"], row["frame_limit"], config["max_pixels"])
    width, height = source[0].size
    frames = pipe(
        prompt=row["prompt"],
        source_video=source,
        ref_image=None,
        width=width,
        height=height,
        num_frames=len(source),
        seed=row["seed"],
        **config["sampling"],
    )
    if len(frames) != len(source):
        raise ValueError(f"Expected {len(source)} output frames, got {len(frames)}")
    save_video(frames, Path(row["output"]), fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path)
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
    pipe = DiffusionPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("mlu:0", dtype=torch.bfloat16)
    for row in requests:
        edit(pipe, row, config)
        torch.mlu.empty_cache()


if __name__ == "__main__":
    main()
