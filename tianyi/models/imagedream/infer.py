"""Generate four views with the original ImageDream pixel-conditioned model."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from demo import ImageDreamDiffusion, i2i
from huggingface_hub import hf_hub_download
from imagedream.ldm.util import add_random_background, set_seed
from omegaconf import OmegaConf
from PIL import Image

HERE = Path(__file__).parent
ARCHITECTURE = Path("/opt/tianyi/imagedream/imagedream/configs/sd_v2_base_ipmv.yaml")


def load_model(config, device="cuda"):
    torch.set_num_threads(4)
    checkpoint = hf_hub_download(**config["checkpoint"])
    encoder = hf_hub_download(**config["image_encoder"])
    architecture = OmegaConf.load(ARCHITECTURE)
    clip = architecture.model.params.clip_config.params
    clip.version = encoder
    clip.device = device
    with TemporaryDirectory() as directory:
        architecture_path = Path(directory) / "sd_v2_base_ipmv.yaml"
        OmegaConf.save(architecture, architecture_path)
        args = SimpleNamespace(
            mode="pixel",
            num_frames=5,
            seed=42,
            fp16=True,
            device=device,
            model_name=Path(checkpoint).stem,
            config_path=str(architecture_path),
            ckpt_path=checkpoint,
            use_camera=True,
            size=config["sampling"]["size"],
        )
        return ImageDreamDiffusion(args)


def generate(model, image, prompt, seed, size, step, scale):
    set_seed(seed)
    with Image.open(image) as source:
        condition = add_random_background(source.convert("RGBA"))
    views = i2i(
        model.model,
        size,
        prompt + ", 3d asset",
        model.uc,
        model.sampler,
        ip=condition,
        step=step,
        scale=scale,
        batch_size=model.batch_size,
        ddim_eta=0.0,
        dtype=model.dtype,
        device=model.device,
        camera=model.camera,
        num_frames=model.args.num_frames,
        pixel_control=True,
        transform=model.image_transform,
    )
    if len(views) < 4:
        raise ValueError(f"Expected four generated views, got {len(views)}")
    return condition, views[:4]


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument(
        "--requests", type=Path, help="JSON array of image, prompt, seed and output_dir"
    )
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/imagedream"))
    args = parser.parse_args()
    requests = (
        json.loads(args.requests.read_text())
        if args.requests
        else [
            {
                "image": args.image,
                "prompt": args.prompt,
                "seed": args.seed,
                "output_dir": args.output_dir,
            }
        ]
    )
    config = json.loads((HERE / "config.json").read_text())
    model = load_model(config, device)
    for request in requests:
        condition, views = generate(
            model,
            request["image"],
            request["prompt"],
            request["seed"],
            **config["sampling"],
        )
        output = Path(request["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        condition.save(output / "condition.png")
        for position, view in enumerate(views):
            Image.fromarray(view).convert("RGB").save(output / f"{position:02d}.png")


if __name__ == "__main__":
    main()
