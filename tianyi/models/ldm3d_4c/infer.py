"""Generate RGB and a single-channel depth map with Intel LDM3D-4C."""

from pathlib import Path

import numpy as np
from PIL import Image

from tianyi.models.ldm3d.infer import load_pipeline, run_cli, sample


def load_model(device="cuda"):
    return load_pipeline(Path(__file__).with_name("config.json"), device=device)


def generate(pipe, prompt, seed, *, latents=None):
    result = sample(pipe, prompt, seed, "np", latents=latents)
    rgb = Image.fromarray((result.rgb[0] * 255).astype(np.uint8))
    depth = Image.fromarray((result.depth[0][:, :, 0] * 65535).astype(np.uint16))
    return rgb, depth


if __name__ == "__main__":
    run_cli(__doc__, load_model, generate)
