"""Edit an image with Qwen Image Edit 2509 and DiffSynth ControlNet on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def vae_conv(conv, x, weight, bias, *args, **kwargs):
    if bias is None or x.dtype != torch.bfloat16:
        return conv(x, weight, bias, *args, **kwargs)
    # Round the convolution to BF16 before adding the channel bias.
    output = conv(x, weight, None, *args, **kwargs)
    return output + bias.reshape(1, -1, *([1] * (output.ndim - 2)))


def load_pipeline(load, config):
    model, clip, vae, control = load(config)
    for layer in vae.first_stage_model.modules():
        if (
            isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d))
            and layer.bias is not None
        ):
            layer._conv_forward = partial(vae_conv, layer._conv_forward)
    return model, clip, vae, control


def joint_attention(attend, q, k, v, heads, mask, **kwargs):
    tokens = q.size(-2)
    if tokens < 12500 or mask is not None or not kwargs.get("skip_reshape"):
        return attend(q, k, v, heads, mask, **kwargs)

    # Keep the full key and value sequence for each HD or 4K query tile.
    rows = 512 if tokens <= 12500 else 192
    output = q.new_empty((q.size(0), tokens, heads * q.size(-1)))
    for start in range(0, tokens, rows):
        end = min(start + rows, tokens)
        output[:, start:end] = attend(q[..., start:end, :], k, v, heads, mask, **kwargs)
    return output


def main():
    set_precision()
    from comfy import model_management
    from comfy.ldm.qwen_image import model

    from tianyi.models.qwen_edit_2509_workflow import infer

    default_bf16 = model_management.should_use_bf16

    def use_bf16(device=None, *args, **kwargs):
        if device is None or torch.device(device).type == "mlu":
            return not model_management.FORCE_FP32 and torch.mlu.is_bf16_supported()
        return default_bf16(device, *args, **kwargs)

    attention = partial(joint_attention, model.optimized_attention_masked)
    with (
        patch.object(model_management, "should_use_bf16", use_bf16),
        patch.object(model, "optimized_attention_masked", attention),
    ):
        run_cli(
            partial(load_pipeline, infer.load_pipeline),
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )


if __name__ == "__main__":
    main()
