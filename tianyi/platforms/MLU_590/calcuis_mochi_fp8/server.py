"""Load unscaled Mochi FP8 tensors and match PyTorch 2.6 RMSNorm rounding."""

import sys

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def cast_weights(state_dict, dtype):
    # These checkpoints store E4M3FN weights without per-tensor scales.
    return {
        key: value.detach().cpu().to(dtype)
        if isinstance(value, torch.Tensor) and value.dtype == torch.float8_e4m3fn
        else value
        for key, value in state_dict.items()
    }


def prepare():
    from comfy.model_base import BaseModel
    from comfy.sd import CLIP

    load_model = BaseModel.load_model_weights
    load_text = CLIP.load_sd
    original = F.rms_norm

    def load_model_weights(self, state_dict, unet_prefix="", assign=False):
        weights = cast_weights(state_dict, self.get_dtype())
        return load_model(self, weights, unet_prefix=unet_prefix, assign=assign)

    def load_sd(self, state_dict, full_model=False):
        dtype = next(self.cond_stage_model.parameters()).dtype
        return load_text(self, cast_weights(state_dict, dtype), full_model=full_model)

    def rms_norm(input, normalized_shape, weight=None, eps=None):
        if input.device.type == "mlu" and input.dtype == torch.bfloat16:
            qk = (
                weight is not None and tuple(normalized_shape) == (128,) and eps == 1e-5
            )
            unweighted = (
                weight is None
                and tuple(normalized_shape) == (input.size(-1),)
                and eps == 1e-6
            )
            if qk or unweighted:
                rounded = torch.tensor(eps, device="cpu", dtype=input.dtype).item()
                x = input.float()
                norm = (
                    x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).add_(rounded))
                ).to(input.dtype)
                return norm if weight is None else norm * weight
        return original(input, normalized_shape, weight, eps)

    BaseModel.load_model_weights = load_model_weights
    CLIP.load_sd = load_sd
    F.rms_norm = rms_norm


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare)
