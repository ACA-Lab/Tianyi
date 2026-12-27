"""Edit each video frame with SDXL and the previous generated frame."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from PIL import Image

from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device=None):
    controls = [
        ControlNetModel.from_pretrained(
            **source, torch_dtype=torch.float16, use_safetensors=True
        )
        for source in config["controlnets"]
    ]
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        download_files(**config["base"]), controlnet=controls, torch_dtype=torch.float16
    )
    if device is not None:
        return pipe.to(device)
    pipe.enable_model_cpu_offload()
    return pipe


def frame_rate(video):
    return subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "csv=p=0",
            str(video),
        ],
        text=True,
    ).strip()


def edit_video(
    pipe,
    config,
    video,
    prompt,
    seed,
    output,
    frame_limit,
    initial_image,
    *,
    fps=None,
    ffmpeg="ffmpeg",
):
    fps = fps or frame_rate(video)
    source_limit = ["-frames:v", str(frame_limit)] if frame_limit else []
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with TemporaryDirectory() as path:
        work = Path(path)
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                *source_limit,
                "-vsync",
                "0",
                "-start_number",
                "0",
                str(work / "source%04d.png"),
            ],
            check=True,
        )
        sources = sorted(work.glob("source*.png"))
        with Image.open(initial_image or sources[0]) as first:
            previous = first.convert("RGB")
        for index, source in enumerate(sources):
            with Image.open(source) as image:
                edges = cv2.Canny(
                    np.asarray(image.convert("RGB")), *config["canny_thresholds"]
                )
            previous = pipe(
                prompt,
                generator=generator,
                image=[previous, Image.fromarray(edges).convert("RGB")],
                **config["sampling"],
            ).images[0]
            previous.save(work / f"output{index:04d}.png")
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-framerate",
                fps,
                "-start_number",
                "0",
                "-i",
                str(work / "output%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


def main(*, loader=load_pipeline, edit=edit_video):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-image", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.prompt is None or args.output is None:
            parser.error("--video requires --prompt and --output")
        requests = [
            {
                "video": args.video,
                "prompt": args.prompt,
                "seed": args.seed,
                "output": args.output,
                "initial_image": args.initial_image,
            }
        ]
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    for source in config["controlnets"]:
        source["pretrained_model_name_or_path"] = source.pop("repo_id")
    pipe = loader(config)
    for request in requests:
        edit(
            pipe,
            config,
            Path(request["video"]),
            request["prompt"],
            request["seed"],
            Path(request["output"]),
            request.get("frame_limit"),
            request.get("initial_image"),
        )


if __name__ == "__main__":
    main()
