"""Restore a portrait with the ASASR super-resolution and DPO adapters for FLUX.1-dev."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from src.flux.condition import Condition
from src.flux.generate import generate, seed_everything
from tools.color_fix import adain_color_fix


def build_pipeline():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = FluxPipeline.from_pretrained(
        config["base_repo"],
        revision=config["base_revision"],
        torch_dtype=torch.bfloat16,
    )
    for name, filename in (
        ("sr", "sr_lora/pytorch_lora_weights_v2.safetensors"),
        ("dpo", "dpo_lora/adapter_model.safetensors"),
    ):
        path = Path(
            hf_hub_download(config["repo_id"], filename, revision=config["revision"])
        )
        pipe.load_lora_weights(
            str(path.parent), weight_name=path.name, adapter_name=name
        )
    pipe.set_adapters(["sr", "dpo"], adapter_weights=[1.0, 1.0])
    return pipe


def load_model():
    pipe = build_pipeline()
    pipe.enable_model_cpu_offload()
    return pipe


def upscale(pipe, image, *, seed, set_seed=seed_everything):
    image = image.convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize(
        (512, 512), Image.Resampling.BICUBIC
    )
    condition = Condition("sr", image)
    set_seed(seed)
    output = generate(
        pipe,
        prompt="",
        conditions=[condition],
        default_lora=True,
        num_inference_steps=28,
        guidance_scale=3.5,
    ).images[0]
    return adain_color_fix(output, image)


def main(load=load_model, restore=upscale):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        output = restore(load(), image, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.save(args.output)


if __name__ == "__main__":
    main()
