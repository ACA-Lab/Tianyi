"""Text-conditioned 4× image upscaling with DeepFloyd IF stage II."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import IFSuperResolutionPipeline
from huggingface_hub import snapshot_download
from PIL import Image


def load(config_file, *, device="cuda:0"):
    config = json.loads(config_file.read_text())
    path = snapshot_download(**config["snapshot"])
    pipe = IFSuperResolutionPipeline.from_pretrained(
        path, variant="fp16", torch_dtype=torch.float16
    )
    pipe.enable_model_cpu_offload(device=torch.device(device))
    return pipe


@torch.inference_mode()
def upscale(model, image, seed, *, prompt):
    result = model(
        image=image.convert("RGB"),
        prompt=prompt,
        generator=torch.Generator().manual_seed(seed),
        num_inference_steps=50,
        guidance_scale=4.0,
        noise_level=250,
        clean_caption=False,
    )
    if any(result.nsfw_detected) or any(result.watermark_detected):
        raise ValueError("DeepFloyd IF flagged the generated image")
    return result.images[0].convert("RGB")


def main(load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pipe = load_model()
    with Image.open(args.image) as image:
        result = upscale(pipe, image, args.seed, prompt=args.prompt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
