"""Restore an image with a one-step InvSR noise predictor and the SD-Turbo base."""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from PIL import Image
from sampler_invsr import InvSamplerSR
from skimage import img_as_ubyte
from utils.util_image import img2tensor


def load_model(variant):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(
        config["repo_id"], config["checkpoints"][variant], revision=config["revision"]
    )
    settings = OmegaConf.load("/opt/tianyi/invsr/configs/sample-sd-turbo.yaml")
    settings.timesteps = [200]
    settings.seed = 42
    settings.basesr.chopping.extra_bs = 8
    settings.model_start.ckpt_path = checkpoint
    settings.sd_pipe.params.pretrained_model_name_or_path = config["base_repo"]
    settings.sd_pipe.params.revision = config["base_revision"]
    settings.sd_pipe.params.cache_dir = None
    return InvSamplerSR(settings)


def upscale(model, image, *, seed, device="cuda"):
    model.setup_seed(seed)
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    result = model.sample_func(img2tensor(pixels).to(device))[0]
    return Image.fromarray(img_as_ubyte(result))


def main(*, load=load_model, restore=upscale, variants=("v5", "diftune")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=variants, default=variants[0])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        restored = restore(load(args.variant), image, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    restored.save(args.output)


if __name__ == "__main__":
    main()
