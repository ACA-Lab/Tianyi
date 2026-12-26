"""Run the Illustrious ComfyUI schedule on CPU and the UNet on C500."""

from copy import copy
from functools import wraps
from unittest.mock import patch

import comfy.samplers
import torch
from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500.illustrious_eye_size.convolution import split_bias

NODE_CLASS_MAPPINGS = {}
calculate_sigmas = comfy.samplers.calculate_sigmas
init_unet = UNetModel.__init__


def cpu_schedule(model_sampling, scheduler_name, steps):
    sampling = copy(model_sampling)
    sampling._buffers = {
        name: value.detach().cpu().clone()
        for name, value in model_sampling.named_buffers(recurse=False)
    }
    return calculate_sigmas(sampling, scheduler_name, steps)


def group_norm(input, num_groups, weight, bias, eps=1e-5):
    with torch.autocast(input.device.type, enabled=False):
        x = input.float().reshape(
            len(input), num_groups, input.shape[1] // num_groups, -1
        )
        mean = x.mean((2, 3), keepdim=True).half().float()
        variance = x.var((2, 3), correction=0, keepdim=True)
        inv_std = (variance + eps).rsqrt().half().float()
        scale = inv_std * weight.float().view(1, num_groups, -1, 1)
        offset = bias.float().view(1, num_groups, -1, 1) - scale * mean
        # Round the affine result once, after the multiply and add.
        output = x.double() * scale.double() + offset.double()
        return output.float().half().view_as(input)


@wraps(init_unet)
def init_illustrious(model, *args, **kwargs):
    init_unet(model, *args, **kwargs)
    split_bias(model)
    forward = model._forward

    @wraps(forward)
    def denoise(*args, **kwargs):
        with patch.object(F, "group_norm", group_norm):
            return forward(*args, **kwargs)

    model._forward = denoise


comfy.samplers.calculate_sigmas = cpu_schedule
UNetModel.__init__ = init_illustrious
