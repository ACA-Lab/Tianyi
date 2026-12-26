"""Restore an image with DiffBIR v1 general, SwinIR and 50-step DDIM."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from huggingface_hub import hf_hub_download
from inference import process
from ldm.xformers_state import disable_xformers
from omegaconf import OmegaConf
from PIL import Image
from utils.common import instantiate_from_config, load_state_dict
from utils.image import auto_resize, pad

CONFIG = Path("/opt/tianyi/diffbir-v1/configs/model/cldm.yaml")


def load_model(device="cuda:0", *, checkpoint_hashes=None):
    source = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = {"repo_id": source["repo_id"], "revision": source["revision"]}
    disable_xformers()
    config = OmegaConf.load(CONFIG)
    # The full checkpoint includes the OpenCLIP encoder.
    config.params.cond_stage_config.params.version = None
    model = instantiate_from_config(config)
    for component, filename in [
        (model, "general_full_v1.ckpt"),
        (model.preprocess_model, "general_swinir_v1.ckpt"),
    ]:
        path = hf_hub_download(filename=filename, **weights)
        with open(path, "rb") as file:
            if checkpoint_hashes is not None:
                digest = hashlib.sha256()
                for block in iter(lambda: file.read(8 << 20), b""):
                    digest.update(block)
                if digest.hexdigest() != checkpoint_hashes[filename]:
                    raise ValueError(
                        f"Unexpected DiffBIR checkpoint contents: {filename}"
                    )
                file.seek(0)
            state = torch.load(
                file, map_location="cpu", weights_only=checkpoint_hashes is None
            )
        load_state_dict(component, state, strict=True)
        del state
    model.freeze()
    return model.to(device)


def upscale(model, image, *, seed, seed_everything=pl.seed_everything):
    seed_everything(seed)
    full = image.convert("RGB").resize(
        (4 * image.width, 4 * image.height), Image.Resampling.BICUBIC
    )
    grid = auto_resize(full, 512)
    padded = pad(np.asarray(grid), scale=64)
    images, _ = process(
        model,
        [padded],
        sampler="ddim",
        steps=50,
        strength=1,
        color_fix_type="wavelet",
        disable_preprocess_model=False,
    )
    result = Image.fromarray(images[0][: grid.height, : grid.width])
    return (
        result.resize(full.size, Image.Resampling.LANCZOS)
        if grid.size != full.size
        else result
    )


def main(*, load=load_model, restore=upscale):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--image requires --output")

    model = load()
    for request in requests:
        with Image.open(request["image"]) as image:
            restored = restore(model, image, seed=request["seed"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        restored.save(output)


if __name__ == "__main__":
    main()
