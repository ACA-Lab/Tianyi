"""Generate Tune-A-Video Redshift Man Skiing clips on MetaX C500."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion.safety_checker import (
    StableDiffusionSafetyChecker,
)
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPFeatureExtractor

from tianyi.models.tuneavideo_redshift_man_skiing import infer
from tianyi.models.tuneavideo_video import load_pipeline
from tianyi.models.video_diffusion import read_requests, write_video


def load_frame_checker():
    weights = snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        allow_patterns=[
            "feature_extractor/preprocessor_config.json",
            "safety_checker/config.json",
            "safety_checker/model.safetensors",
        ],
    )
    return (
        CLIPFeatureExtractor.from_pretrained(Path(weights) / "feature_extractor"),
        StableDiffusionSafetyChecker.from_pretrained(
            Path(weights) / "safety_checker", use_safetensors=True
        ),
    )


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(5)
    extractor, checker = load_frame_checker()
    pipe = load_pipeline(config)
    for row in requests:
        generator = torch.Generator("cuda:0").manual_seed(row["seed"])
        video = pipe(row["prompt"], generator=generator, **config["sampling"]).videos[0]
        frames = (video.permute(1, 2, 3, 0).numpy() * 255).round().astype(np.uint8)
        inputs = extractor(
            [Image.fromarray(frame) for frame in frames], return_tensors="pt"
        )
        _, flagged = checker(clip_input=inputs.pixel_values, images=frames.copy())
        if len(flagged) != len(frames) or any(flagged):
            raise RuntimeError("Video failed the frame safety check")
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, output, config["fps"])


if __name__ == "__main__":
    main()
