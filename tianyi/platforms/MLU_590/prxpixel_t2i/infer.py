"""Generate images with Photoroom PRXPixel on MLU590."""

import warnings
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers.models.transformers.transformer_prx import PRXEmbedND

from tianyi.models.prxpixel_t2i.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

native_rope = PRXEmbedND.rope


def cpu_rope(embedder, positions, dim, theta):
    if positions.device.type != "mlu":
        return native_rope(embedder, positions, dim, theta)
    return native_rope(embedder, positions.cpu(), dim, theta).to(positions.device)


def main():
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")
    torch.set_num_threads(4)
    PRXEmbedND.rope = cpu_rope
    config = Path(__file__).resolve().parents[3] / "models/prxpixel_t2i/config.json"
    run_cli(
        partial(load_pipeline, offload_device="mlu"),
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
