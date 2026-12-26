"""Generate unconditional LSUN bedrooms with Sony's one-step CTM sampler."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from image_sample import (
    create_argparser,
    create_model_and_diffusion,
    get_generator,
    karras_sample,
)
from PIL import Image


def main(*, device="cuda", initial_noise=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    author_parser = create_argparser()
    author_parser.set_defaults(**config["model"])
    settings = author_parser.parse_args([])
    model, diffusion = create_model_and_diffusion(settings)
    checkpoint = hf_hub_download(**config["checkpoint"])
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    model.to(device)
    model.convert_to_fp16()
    model.eval()
    shape = (1, settings.in_channels, settings.image_size, settings.image_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for index in range(args.count):
            seed = args.seed + index
            if initial_noise is None:
                generator = get_generator(settings.generator, 1, seed)
                noise = generator.randn(*shape, device=device)
            else:
                noise = initial_noise(shape, seed, device)
            sample = karras_sample(
                diffusion,
                model,
                shape,
                steps=settings.sampling_steps,
                sampler=settings.sampler,
                device=device,
                model_kwargs={},
                sigma_min=settings.sigma_min,
                sigma_max=settings.sigma_max,
                clip_denoised=settings.clip_denoised,
                clip_output=settings.clip_output,
                ctm=True,
                x_T=noise * settings.sigma_max,
            )
            pixels = ((sample[0] + 1) * 127.5).clamp(0, 255).to(torch.uint8)
            image = Image.fromarray(pixels.permute(1, 2, 0).contiguous().cpu().numpy())
            image.save(args.output_dir / f"{index:04d}.png")


if __name__ == "__main__":
    main()
