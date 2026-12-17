"""Generate an image from a hand skeleton and a caption on MLU590."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/controlnet_hands/config.json"


def load_pipeline(checkpoint):
    prepare_runtime()
    from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    torch.set_num_threads(4)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        snapshot_download(**checkpoint, ignore_patterns=["safety_checker/*"]),
        torch_dtype=torch.float16,
        use_safetensors=False,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe.to("mlu:0")


@torch.inference_mode()
def generate(pipe, request, sampling):
    seed = request["seed"]
    noise = normal_noise(seed, 0, 4 * 64 * 64).astype("float16")
    latents = torch.from_numpy(noise).view(1, 4, 64, 64).to("mlu:0")
    with Image.open(request["image"]) as pose:
        rendered = pipe(
            prompt=request["prompt"],
            negative_prompt=request["negative_prompt"],
            image=pose.convert("RGB"),
            width=512,
            height=512,
            generator=torch.Generator("mlu:0").manual_seed(seed),
            latents=latents,
            **sampling,
        ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/hand.png"))
    args = parser.parse_args()
    if args.image and not args.prompt:
        parser.error("--image requires --prompt")
    requests = [vars(args)]
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]

    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config["checkpoint"])
    for request in requests:
        generate(pipe, request, config["sampling"])


if __name__ == "__main__":
    main()
