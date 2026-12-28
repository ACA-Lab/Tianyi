"""Generate a six-view image grid with Zero123++ v1.1."""

import argparse
import json
import random
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from diffusers import EulerAncestralDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image


def load_pipeline(checkpoint, device="cuda"):
    source = Path(snapshot_download(**checkpoint))
    spec = spec_from_file_location("zero123plus_pipeline", source / "inference.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    pipeline = module.Zero123PlusPipeline.from_pretrained(
        source, torch_dtype=torch.float16, local_files_only=True
    ).to(device)
    pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipeline.scheduler.config, timestep_spacing="trailing"
    )
    return pipeline


@torch.inference_mode()
def generate(pipeline, image_path, seed, steps, device="cuda"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    return (
        pipeline(
            image=image,
            num_inference_steps=steps,
            guidance_scale=4.0,
            generator=generator,
        )
        .images[0]
        .convert("RGB")
    )


def main(load=None, *, device="cuda", view_generator=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--image requires --output")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipeline = (
        load_pipeline(config["checkpoint"], device)
        if load is None
        else load(config["checkpoint"])
    )
    for request in requests:
        grid = view_generator(
            pipeline, request["image"], request["seed"], config["steps"], device
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        grid.save(output)


if __name__ == "__main__":
    main()
