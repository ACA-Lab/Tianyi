"""Generate grayscale heightmaps with the Terra-4M Flax checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from huggingface_hub import hf_hub_download
from orbax import checkpoint as ocp
from PIL import Image

from tianyi.models.terra_4m.architecture import Terra, diffusion_schedule

REPO = "novaia/terra-4m"
REVISION = "c432ea63b7274e117c86a7ead8aa6a9e167840af"
CHECKPOINT = "terra_4m_flax_orbax"


def load_parameters():
    config_path = hf_hub_download(REPO, "config.json", revision=REVISION)
    cfg = json.loads(Path(config_path).read_text())
    archive = hf_hub_download(REPO, f"{CHECKPOINT}.zip", revision=REVISION)
    with TemporaryDirectory(prefix="terra-") as work:
        with ZipFile(archive) as source:
            source.extractall(work)
        params = ocp.PyTreeCheckpointer().restore(str(Path(work) / CHECKPOINT))[
            "params"
        ]

    return params, cfg


def load_generator():
    params, cfg = load_parameters()
    model = Terra(
        embedding_dim=cfg["embedding_dim"],
        embedding_max_frequency=cfg["embedding_max_frequency"],
        num_features=cfg["num_features"],
        num_groups=cfg["num_groups"],
        kernel_size=cfg["kernel_size"],
        block_depth=cfg["block_depth"],
        output_channels=cfg["output_channels"],
        activation_fn=getattr(nn, cfg["activation_fn"]),
        dtype=jnp.dtype(cfg["dtype"]),
        param_dtype=jnp.dtype(cfg["param_dtype"]),
    )

    @jax.jit
    def predict(noise, time):
        return jax.lax.stop_gradient(model.apply({"params": params}, noise, time))

    return predict, cfg


def initial_noise(config, seed):
    size = config["image_size"]
    noisy = jax.random.normal(
        jax.random.PRNGKey(seed), (1, size, size, config["output_channels"])
    )
    clip = config["noise_clip"]
    return jnp.clip(noisy, -clip, clip)


def sampling_rates(config, steps):
    step_size = 1.0 / steps
    low, high = config["min_signal_rate"], config["max_signal_rate"]
    for step in range(steps):
        times = jnp.ones((1, 1, 1, 1)) - step * step_size
        noise, signal = diffusion_schedule(times, low, high)
        next_noise, next_signal = diffusion_schedule(times - step_size, low, high)
        yield noise**2, noise, signal, next_noise, next_signal


def sample(predict, config, seed, steps):
    noisy = initial_noise(config, seed)
    for time, noise, signal, next_noise, next_signal in sampling_rates(config, steps):
        residual = predict(noisy, time)
        image = (noisy - noise * residual) / signal
        noisy = next_signal * image + next_noise * residual

    pixels = jnp.clip((image[0, :, :, 0] + 1.0) * 127.5, 0, 255)
    return Image.fromarray(np.asarray(pixels, dtype=np.uint8))


def read_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.count) < 1:
        parser.error("--steps and --count must be positive")

    return args


def main():
    args = read_args(__doc__)
    predict, config = load_generator()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        seed = args.seed + position
        sample(predict, config, seed, args.steps).save(
            args.output_dir / f"generated_{position:03d}_seed{seed}.png"
        )


if __name__ == "__main__":
    main()
