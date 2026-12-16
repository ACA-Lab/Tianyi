"""Generate images from RGB references with Color-Canny ControlNet on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sdxl_philox import patch_first_draw
from tianyi.platforms.MLU_590.sdxl_precision import convolve, project
from tianyi.platforms.MLU_590.timestep_embedding import use_timestep_embedding

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/color_canny_controlnet/config.json"
)


def condition(layer, value):
    # The eight hint convolutions round each patch product before adding bias.
    batch, _, height, width = value.shape
    rows = (height + 2 * layer.padding[0] - 3) // layer.stride[0] + 1
    cols = (width + 2 * layer.padding[1] - 3) // layer.stride[1] + 1
    patches = F.unfold(value, 3, stride=layer.stride, padding=layer.padding)
    patches = patches.transpose(1, 2).reshape(-1, patches.size(1))
    result = F.linear(patches, layer.weight.flatten(1)) + layer.bias
    result = result.reshape(batch, rows, cols, layer.out_channels).permute(0, 3, 1, 2)
    if value.is_contiguous(memory_format=torch.channels_last):
        return result
    return result.contiguous()


def layer_norm(native, input, normalized_shape, weight=None, bias=None, eps=1e-5):
    if (
        input.device.type != "mlu"
        or input.dtype != torch.float16
        or tuple(normalized_shape) != input.shape[-1:]
    ):
        return native(input, normalized_shape, weight, bias, eps)
    value = input.float()
    centered = value - value.mean(-1, keepdim=True)
    value = torch.rsqrt(centered.square().mean(-1, keepdim=True) + eps) * centered
    if weight is not None:
        value = weight.float() * value
    if bias is not None:
        value = value + bias.float()
    return value.half()


def gelu(native, input, approximate="none"):
    if (
        input.device.type != "mlu"
        or input.dtype != torch.float16
        or approximate != "none"
    ):
        return native(input, approximate=approximate)
    x = input.float()
    return (x * 0.5 * (1 + torch.erf(x * 0.7071067811865476))).half()


def load_pipeline(config):
    from tianyi.models.sd15_controlnet.coco import load_pipeline as load_controlnet

    torch.set_num_threads(4)
    pipe = load_controlnet(config, device="mlu:0")
    for model in (pipe.unet, pipe.controlnet, pipe.vae):
        use_centered_group_norm(model, compensate=True)
    for model in (pipe.unet, pipe.controlnet):
        use_timestep_embedding(model.time_proj)
        for name, layer in model.named_modules():
            if (
                type(layer) is torch.nn.Conv2d
                and layer.kernel_size == (3, 3)
                and layer.bias is not None
            ):
                conv = (
                    condition
                    if name.startswith("controlnet_cond_embedding")
                    else convolve
                )
                layer.forward = partial(conv, layer)
            elif layer is model.time_embedding.linear_1 or (
                name.endswith(("attn2.to_k", "attn2.to_v"))
                and layer.in_features == 768
                and layer.out_features == 320
            ):
                layer.forward = partial(project, layer, 128)
    return pipe


def solve_coefficients(native, matrix, rhs):
    # UniPC uses a 2 x 2 system for its second-order corrector.
    return native(matrix.cpu(), rhs.cpu()).to(matrix.device)


def generate(pipe, request, sampling):
    from tianyi.models.color_canny_controlnet.infer import generate as generate_canny

    with (
        patch_first_draw(pipe),
        patch.object(
            torch.linalg, "solve", partial(solve_coefficients, torch.linalg.solve)
        ),
        patch.object(F, "layer_norm", partial(layer_norm, F.layer_norm)),
        patch.object(F, "gelu", partial(gelu, F.gelu)),
    ):
        generate_canny(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    configure()
    run_cli(load_pipeline, generate, CONFIG, __doc__)
