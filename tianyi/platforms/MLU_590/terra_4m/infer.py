"""Generate grayscale heightmaps with Terra-4M on MLU590."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download

from tianyi.platforms.MLU_590.terra_4m.checkpoint import (
    CHECKPOINT,
    map_params,
    restore_params,
)
from tianyi.platforms.MLU_590.terra_4m.model import Terra
from tianyi.platforms.MLU_590.terra_4m.sample import sample

REPO = "novaia/terra-4m"
REVISION = "c432ea63b7274e117c86a7ead8aa6a9e167840af"
MODEL_OPTIONS = (
    "num_features",
    "num_groups",
    "block_depth",
    "kernel_size",
    "output_channels",
    "embedding_dim",
    "embedding_max_frequency",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.count) < 1:
        parser.error("--steps and --count must be positive")

    config = json.loads(
        Path(hf_hub_download(REPO, "config.json", revision=REVISION)).read_text()
    )
    archive = hf_hub_download(REPO, f"{CHECKPOINT}.zip", revision=REVISION)
    weights = map_params(restore_params(archive), config)

    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    device = torch.device("mlu:0")
    model = Terra(**{key: config[key] for key in MODEL_OPTIONS}).to(device).eval()
    model.load_state_dict(
        {key: torch.from_numpy(value.copy()) for key, value in weights.items()}
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    size = config["image_size"]
    shape = (1, size, size, config["output_channels"])
    clip = config["noise_clip"]
    for position in range(args.count):
        seed = args.seed + position
        initial = jax.random.normal(jax.random.PRNGKey(seed), shape)
        initial = np.array(jnp.clip(initial, -clip, clip))
        noisy = torch.from_numpy(initial).to(device).permute(0, 3, 1, 2).contiguous()
        image = sample(
            model,
            noisy,
            args.steps,
            config["min_signal_rate"],
            config["max_signal_rate"],
        )
        image.save(args.output_dir / f"generated_{position:03d}_seed{seed}.png")


if __name__ == "__main__":
    main()
