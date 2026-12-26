"""Run Cool Japan Diffusion for Learning 2.0 on MLU590."""

import struct
from pathlib import Path
from types import MethodType

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def group_norm(self, inputs):
    if inputs.ndim not in (3, 4) or inputs.dtype != torch.float16:
        return torch.nn.GroupNorm.forward(self, inputs)

    spatial = inputs.unsqueeze(-1) if inputs.ndim == 3 else inputs
    batch, channels, _, _ = spatial.shape
    values = spatial.float().reshape(batch, self.num_groups, -1)
    variance, mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)

    # CUDA GroupNorm stores epsilon and its intermediate statistics in FP16.
    eps = struct.unpack("e", struct.pack("e", self.eps))[0]
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    if self.weight is None and self.bias is None:
        return ((values - mean) * inv_std).reshape_as(inputs).half()

    channels_per_group = channels // self.num_groups
    mean = mean.expand(batch, self.num_groups, channels_per_group)
    inv_std = inv_std.expand(batch, self.num_groups, channels_per_group)
    mean = mean.reshape(batch, channels, 1, 1)
    scale = inv_std.reshape(batch, channels, 1, 1)
    if self.weight is not None:
        scale = scale * self.weight.float().reshape(1, channels, 1, 1)
    bias = (
        torch.zeros_like(scale)
        if self.bias is None
        else self.bias.float().reshape(1, channels, 1, 1)
    )
    shift = torch.addcmul(bias, -scale, mean)
    return torch.addcmul(shift, spatial.float(), scale).reshape_as(inputs).half()


def load_pipeline(config):
    from tianyi.models.stable_diffusion import load_pipeline as load_sd

    set_precision()
    torch.set_num_threads(8)
    pipe = load_sd(config, device="mlu:0")
    for component in (pipe.unet, pipe.vae):
        for layer in component.modules():
            if isinstance(layer, torch.nn.GroupNorm):
                layer.forward = MethodType(group_norm, layer)
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "cool_japan_diffusion_for_learning_2_0/config.json",
        __doc__,
    )
