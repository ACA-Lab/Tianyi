"""Generate an image conditioned on a rendered hand pose."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler
from huggingface_hub import snapshot_download
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--requests", type=Path, help="JSONL inference requests")
    parser.add_argument("--prompt")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/hand.png"))
    args = parser.parse_args()
    if args.image and not args.prompt:
        parser.error("--image requires --prompt")
    if args.requests:
        with args.requests.open() as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(
        **config["checkpoint"],
        ignore_patterns=["safety_checker/*"],
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        use_safetensors=False,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")

    for request in requests:
        with Image.open(request["image"]) as image:
            condition = image.convert("RGB")
        with torch.inference_mode():
            rendered = pipe(
                prompt=request["prompt"],
                negative_prompt=request["negative_prompt"],
                image=condition,
                generator=torch.Generator(device="cuda").manual_seed(request["seed"]),
                **config["sampling"],
            ).images[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        rendered.save(output)


if __name__ == "__main__":
    main()
