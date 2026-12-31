"""Double the spatial resolution of an LTX-Video frame sequence on Ascend 910B."""

from types import MethodType
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from diffusers.models.autoencoders import vae
from diffusers.models.normalization import RMSNorm

from tianyi.models.ltxv_spatial_upscaler import infer
from tianyi.platforms.Ascend_910B.noise import sfu_noise
from tianyi.platforms.Ascend_910B.normalization import rms_norm

decode = infer.decode
save_frames = infer.save_frames


def load_model():
    torch.npu.set_device(0)
    pipe = infer.load_model(device="npu")
    # The fused NPU kernel needs a scale, but the VAE omits it.
    for layer in pipe.vae.modules():
        if isinstance(layer, RMSNorm) and layer.weight is None and layer.bias is None:
            layer.forward = MethodType(rms_norm, layer)
    return pipe


def upscale(pipe, frames, seed):
    with patch.object(vae, "randn_tensor", sfu_noise):
        return infer.upscale(pipe, frames, seed, generator_device="cpu")


if __name__ == "__main__":
    infer.main(load=load_model, upscale_frames=upscale)
