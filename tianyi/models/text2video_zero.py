"""Generate a zero-shot text-to-video clip with PAIR's DreamBooth weights."""

import json
from pathlib import Path

import numpy as np
import torch
from diffusers import TextToVideoZeroPipeline

from tianyi.models.video_diffusion import read_requests, write_video


def generate(
    config_path, description, *, device="cuda:0", pipeline_class=TextToVideoZeroPipeline
):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    pipe = pipeline_class.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        use_safetensors=False,
        safety_checker=None,
        feature_extractor=None,
    ).to(device)
    with torch.inference_mode():
        for row in requests:
            generator = torch.Generator(device).manual_seed(row["seed"])
            frames = pipe(
                prompt=row["prompt"], generator=generator, **config["sampling"]
            ).images
            # The native decoder returns RGB floats. The archived exporter rounded them to bytes.
            pixels = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
            path = Path(row["output"])
            path.parent.mkdir(parents=True, exist_ok=True)
            write_video(pixels, path, fps=config["fps"])
