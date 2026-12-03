"""Load the task transformer and select native CATVTON-FLUX outputs."""

from pathlib import Path

import torch
from diffusers import FluxFillPipeline, FluxTransformer2DModel


def load_pipeline(config):
    transformer = FluxTransformer2DModel.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    return FluxFillPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-Fill-dev",
        revision="358293da0354175698b67ec8299acf928313a78a",
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )


def extract(run, pipe, request, sampling):
    person, mask = request["image"]
    garment, tryon = run(
        image_path=str(person),
        mask_path=str(mask),
        seed=request["seed"],
        pipe=pipe,
        **sampling,
    )
    target = Path(request["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    garment.save(target)
    supplemental = target.parent / "supplemental"
    supplemental.mkdir(exist_ok=True)
    tryon.save(supplemental / target.name)


def try_on(run, pipe, request, sampling):
    person, mask, garment = request["image"]
    _, image = run(
        image_path=str(person),
        mask_path=str(mask),
        garment_path=str(garment),
        seed=request["seed"],
        pipe=pipe,
        **sampling,
    )
    target = Path(request["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
