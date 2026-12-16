"""Run Tune-A-Video with the A100 initial noise and PNDM schedule."""

import sys
from pathlib import Path

import huggingface_hub
import torch

from tianyi.platforms.MLU_590.text_to_video_sd import draw_latents, prepare


def initial_noise(pipe, sampling, generator):
    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.unet.in_channels,
        sampling["video_length"],
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    return draw_latents(
        shape, generator=generator, device=generator.device, dtype=torch.float16
    )


def run(model):
    prepare()
    sys.modules["mistral_common"] = None
    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download

    from tianyi.models.tuneavideo_video import generate

    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    generate(config, device="mlu:0", initial_noise=initial_noise)
