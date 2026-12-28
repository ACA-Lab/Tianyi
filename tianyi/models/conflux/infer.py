"""Generate synthetic chest CT volumes with the ConFlux headless pipeline."""

import argparse
import os
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from pipeline import AGE_GROUPS, FINDINGS, KERNELS, cond_vector, generate_volume, load

REPO = "gevaertlab/conflux"
REVISION = "0c3fc08cdb1d7627cf1e9ccc1bd93a939e6039d7"
DEVICE = "cuda:0"


def load_pipeline():
    weights = snapshot_download(
        REPO,
        revision=REVISION,
        allow_patterns=[
            "chest-ct/config.json",
            "chest-ct/dit.safetensors",
            "chest-ct/vae.safetensors",
        ],
    )
    os.environ["CONFLUX_LOCAL"] = weights
    return tuple(load()["spatial_size"])


def main(*, device=DEVICE):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finding", action="append", choices=FINDINGS, default=[])
    parser.add_argument("--sex", choices=("F", "M"), required=True)
    parser.add_argument("--age", choices=AGE_GROUPS, required=True)
    parser.add_argument("--kernel", choices=KERNELS, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1 or args.steps < 1:
        parser.error("--count and --steps must be positive")

    shape = load_pipeline()
    condition = cond_vector(
        args.finding, sex=args.sex, age=args.age, kernel=args.kernel
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        seed = args.seed + index
        volume = generate_volume(condition, steps=args.steps, seed=seed, device=device)
        if (
            volume.shape != shape
            or not np.isfinite(volume).all()
            or volume.std() < 0.05
        ):
            raise ValueError(f"Invalid generated volume for seed {seed}")
        path = args.output_dir / f"conflux_{index:03d}_seed{seed}.npy"
        np.save(path, volume.astype(np.float32), allow_pickle=False)
        print(path, flush=True)


if __name__ == "__main__":
    main()
