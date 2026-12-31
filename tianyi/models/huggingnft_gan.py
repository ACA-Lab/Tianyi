"""Generate unconditional images with the authors' Lightweight GAN generator."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingnft.lightweight_gan.lightweight_gan import Generator
from PIL import Image

GENERATOR_KEYS = (
    "image_size",
    "latent_dim",
    "fmap_max",
    "fmap_inverse_coef",
    "transparent",
    "greyscale",
    "attn_res_layers",
    "freq_chan_attn",
)


def load_generator(repo_id, revision, device="cuda:0"):
    config_file = hf_hub_download(repo_id, "config.json", revision=revision)
    config = json.loads(Path(config_file).read_text())
    generator = Generator(**{key: config[key] for key in GENERATOR_KEYS}).eval()
    checkpoint_path = hf_hub_download(repo_id, "model.pt", revision=revision)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("GAN", checkpoint)
    generator.load_state_dict(
        {name[2:]: value for name, value in state.items() if name.startswith("G.")},
        strict=True,
    )
    return generator.to(device), config["latent_dim"]


def cuda_latents(dimension, seeds):
    return torch.stack(
        [
            torch.randn(
                dimension,
                device="cuda:0",
                generator=torch.Generator(device="cuda:0").manual_seed(seed),
            )
            for seed in seeds
        ]
    )


@torch.inference_mode()
def generate(model, dimension, output, count, seed, batch_size, sample=cuda_latents):
    output.mkdir(exist_ok=True, parents=True)
    with (output / "samples.jsonl").open("w") as manifest:
        for start in range(0, count, batch_size):
            positions = range(start, min(start + batch_size, count))
            latents = sample(dimension, range(seed + start, seed + positions.stop))
            pixels = (
                model(latents)
                .clamp(0, 1)
                .mul(255)
                .byte()
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            for i, array in zip(positions, pixels):
                file = output / f"{i:05d}.png"
                # A shared filesystem can return an empty read just after a write.
                buffer = BytesIO()
                Image.fromarray(array).save(buffer, format="PNG")
                png = buffer.getvalue()
                file.write_bytes(png)
                row = {
                    "position": i,
                    "seed": seed + i,
                    "file": file.name,
                    "sha256": hashlib.sha256(png).hexdigest(),
                }
                manifest.write(json.dumps(row) + "\n")


def run_cli(config_file, *, device="cuda:0", sample=cuda_latents):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = json.loads(config_file.read_text())
    model, dimension = load_generator(config["repo_id"], config["revision"], device)
    generate(
        model,
        dimension,
        args.output_dir,
        args.count,
        args.seed,
        config["batch_size"],
        sample,
    )
