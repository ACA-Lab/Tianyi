"""Restore an RGB image with the InstantIR author pipeline on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli

DEVICE = "mlu:0"
CONFIG = Path(__file__).resolve().parents[3] / "models/instantir/config.json"


def install_vae_cast(pipe):
    decoder = pipe.vae.decoder

    def cast_for_up_block(_module, _inputs, output):
        dtype = next(decoder.up_blocks[0].parameters()).dtype
        if output.dtype == torch.float16 and dtype == torch.float32:
            # The SDXL VAE upcasts its decoder after loading the pipeline.
            return output.to(dtype)
        return output

    decoder.mid_block.register_forward_hook(cast_for_up_block)


def load_pipeline(config):
    sys.modules["transformer_engine"] = None

    from tianyi.models.instantir import infer
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = infer.load_pipeline(config, device=DEVICE)
    install_vae_cast(pipe)
    return pipe


def edit(pipe, request, sampling):
    from tianyi.models.instantir import infer

    return infer.edit(pipe, request, sampling, generator_device=DEVICE)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
