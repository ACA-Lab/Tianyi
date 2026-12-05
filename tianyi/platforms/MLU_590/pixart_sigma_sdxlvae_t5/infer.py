"""Run PixArt Sigma with the SDXL VAE and T5 on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.pixart_sigma_sdxlvae_t5.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.pixart import MODELS
from tianyi.platforms.MLU_590.t5 import use_weight_dtype_for_norms


def load_model(config):
    pipe = load_pipeline(config, device="mlu:0")
    use_weight_dtype_for_norms(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    run_cli(load_model, MODELS / "pixart_sigma_sdxlvae_t5" / "config.json", __doc__)
