"""Generate 256 × 256 Terra-4M heightmaps on MetaX C500."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from orbax import checkpoint as ocp
from PIL import Image

from tianyi.models.terra_4m.architecture import diffusion_schedule
from tianyi.models.terra_4m.infer import CHECKPOINT, REPO, REVISION
from tianyi.platforms.MUXI_C500.terra_4m.denoiser import Terra


def load_generator(device):
    config = hf_hub_download(REPO, "config.json", revision=REVISION)
    cfg = json.loads(Path(config).read_text())
    archive = hf_hub_download(REPO, f"{CHECKPOINT}.zip", revision=REVISION)
    with TemporaryDirectory(prefix="terra-") as work:
        with ZipFile(archive) as source:
            source.extractall(work)
        params = ocp.PyTreeCheckpointer().restore(str(Path(work) / CHECKPOINT))[
            "params"
        ]
    return Terra(params, cfg, device), cfg


def sampling_rates(cfg, steps, device):
    low, high = cfg["min_signal_rate"], cfg["max_signal_rate"]
    rates = []
    step_size = 1.0 / steps
    for step in range(steps):
        time = jnp.ones((1, 1, 1, 1)) - step * step_size
        noise, signal = diffusion_schedule(time, low, high)
        next_noise, next_signal = diffusion_schedule(time - step_size, low, high)
        rates.append((noise**2, noise, signal, next_noise, next_signal))
    return torch.from_numpy(np.array(rates)).to(device)


def sample(model, cfg, seed, rates):
    size = cfg["image_size"]
    noise = jax.random.normal(
        jax.random.PRNGKey(seed), (1, size, size, cfg["output_channels"])
    )
    clip = cfg["noise_clip"]
    noisy = torch.from_numpy(np.array(jnp.clip(noise, -clip, clip))).to(rates.device)
    for time, noise, signal, next_noise, next_signal in rates:
        residual = model(noisy, time)
        image = (noisy - noise * residual) / signal
        noisy = next_signal * image + next_noise * residual
    pixels = ((image[0, :, :, 0] + 1) * 127.5).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(pixels.cpu().numpy())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.count) < 1:
        parser.error("--steps and --count must be positive")

    jax.config.update("jax_platforms", "cpu")
    device = torch.device("cuda:0")
    model, cfg = load_generator(device)
    rates = sampling_rates(cfg, args.steps, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        seed = args.seed + position
        image = sample(model, cfg, seed, rates)
        image.save(args.output_dir / f"generated_{position:03d}_seed{seed}.png")


if __name__ == "__main__":
    main()
