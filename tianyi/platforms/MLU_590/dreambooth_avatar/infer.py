"""Generate DreamBooth Avatar images with MLU590 denoising."""

import sys
from functools import wraps
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/dreambooth_avatar/config.json"


def load_pipeline(config):
    for package in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[package] = None

    import torch

    from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_sd_pipeline(config, device="mlu:0")
    encode_prompt = pipe.encode_prompt
    encoder = pipe.text_encoder

    @wraps(encode_prompt)
    def encode_on_cpu(prompt, device, *args, **kwargs):
        encoder.to("cpu")
        try:
            embeddings = encode_prompt(prompt, torch.device("cpu"), *args, **kwargs)
        finally:
            encoder.to(device)
        return tuple(embedding.to(device) for embedding in embeddings)

    pipe.encode_prompt = encode_on_cpu
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
