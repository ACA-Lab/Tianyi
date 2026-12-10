"""Refine an RGB image directly with the SDXL 1.0 refiner on MLU590."""

from functools import wraps
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_refiner_1_img2img import infer
from tianyi.platforms.MLU_590.precision import set_precision


class VAEAttention(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not scaled_dot_product_attention:
            return func(*args, **kwargs)

        query, key, value = args[:3]
        if (
            query.dtype != torch.float32
            or query.shape[1:] != (1, 129600, 512)
            or query.shape != key.shape
            or key.shape != value.shape
            or args[3:]
            or kwargs.get("attn_mask") is not None
            or kwargs.get("dropout_p", 0.0)
            or kwargs.get("is_causal", False)
        ):
            return func(*args, **kwargs)

        # Split only query rows so each chunk attends to the original full K/V.
        return torch.cat(
            [func(chunk, key, value, **kwargs) for chunk in query.split(512, dim=2)],
            dim=2,
        )


def chunk_mid_block(block):
    forward = block.forward

    @wraps(forward)
    def run(*args, **kwargs):
        with VAEAttention():
            return forward(*args, **kwargs)

    block.forward = run


def load_pipeline(config):
    set_precision()
    pipe = infer.load_pipeline(config, device="mlu:0")
    chunk_mid_block(pipe.vae.encoder.mid_block)
    chunk_mid_block(pipe.vae.decoder.mid_block)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
