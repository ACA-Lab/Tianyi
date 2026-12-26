"""Generate a Wan2.1 VACE video between a reference image and a fixed final frame."""

import json
from pathlib import Path

import torch
from diffusers import UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_video
from PIL import Image

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_vace import load_pipeline


@torch.inference_mode()
def main(device="cuda"):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    size = (sampling["width"], sampling["height"])
    interior = sampling["num_frames"] - 2
    last = (
        load_video(config["last_frame_video"])[-1]
        .convert("RGB")
        .resize(size, Image.Resampling.LANCZOS)
    )
    gray = Image.new("RGB", size, (128, 128, 128))
    boundary = Image.new("L", size, 0)
    mask = [boundary] + [Image.new("L", size, 255)] * interior + [boundary]
    pipe = load_pipeline(config)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=config["flow_shift"]
    )
    pipe.to(device)
    for row in requests:
        with Image.open(row["image"]) as source:
            first = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        video = [first] + [gray] * interior + [last]
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        frames = pipe(
            video=video,
            mask=mask,
            prompt=row["prompt"],
            generator=generator,
            **sampling,
        ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
