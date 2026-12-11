"""Load unconditional diffusion checkpoints and generate native images from seeded noise."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel

from tianyi.models.text_to_image import download_component


def load_flat_pipeline(
    repo_id,
    revision,
    *,
    use_safetensors=True,
    dtype=torch.float32,
    device="cuda",
    pipeline_class=DDPMPipeline,
    scheduler_class=DDPMScheduler,
):
    extension = "safetensors" if use_safetensors else "bin"
    folder = download_component(
        {"repo_id": repo_id, "revision": revision},
        "",
        [
            "config.json",
            "scheduler_config.json",
            f"diffusion_pytorch_model.{extension}",
        ],
    )
    unet = UNet2DModel.from_pretrained(
        folder, torch_dtype=dtype, use_safetensors=use_safetensors
    )
    scheduler = scheduler_class.from_pretrained(folder)
    return pipeline_class(unet=unet, scheduler=scheduler).to(device)


def run_cli(
    config_path,
    *,
    device="cuda",
    pipeline_class=DDPMPipeline,
    scheduler_class=DDPMScheduler,
    load_pipeline=None,
    validate_image=None,
    generator_device=None,
    **load_options,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = json.loads(config_path.read_text())
    repo = config["repo_id"]
    revision = config["revision"]
    use_safetensors = config.get("use_safetensors", True)
    dtype = getattr(torch, config.get("torch_dtype", "float32"))
    if load_pipeline is not None:
        pipe = load_pipeline(repo, revision, dtype=dtype, device=device)
    elif config["component_layout"] == "subfolders":
        pipe = pipeline_class.from_pretrained(
            repo,
            revision=revision,
            use_safetensors=use_safetensors,
            torch_dtype=dtype,
            **load_options,
        ).to(device)
    else:
        pipe = load_flat_pipeline(
            repo,
            revision,
            use_safetensors=use_safetensors,
            dtype=dtype,
            device=device,
            pipeline_class=pipeline_class,
            scheduler_class=scheduler_class,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = config["batch_size"]
    generator_device = generator_device or config.get("generator_device", device)
    mode = config.get("output_mode", "RGB")
    if config.get("seed_global_rng", False):
        torch.manual_seed(args.seed)
    for start in range(0, args.count, batch_size):
        positions = range(start, min(start + batch_size, args.count))
        generators = [
            torch.Generator(generator_device).manual_seed(args.seed + i)
            for i in positions
        ]
        images = pipe(
            batch_size=len(positions),
            generator=generators[0] if batch_size == 1 else generators,
            num_inference_steps=config["num_inference_steps"],
        ).images
        for i, image in zip(positions, images):
            image = image.convert(mode)
            if validate_image is not None:
                validate_image(image)
            image.save(args.output_dir / f"{i:04d}.png")
