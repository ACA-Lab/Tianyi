"""Restore an image with DiffBIR v1 general, SwinIR and 50-step DDIM."""

import argparse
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


def load_model():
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
        load_state_dict(
            component,
            torch.load(path, map_location="cpu", weights_only=True),
            strict=True,
        )
    model.freeze()
    return model.cuda()


def upscale(model, image, *, seed):
    pl.seed_everything(seed)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = load_model()
    with Image.open(args.image) as image:
        restored = upscale(model, image, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    restored.save(args.output)


if __name__ == "__main__":
    main()
