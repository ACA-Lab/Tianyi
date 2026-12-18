"""Edit an RGB image with Qwen Image Edit 2511 on MLU590."""

from functools import partial
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def conv_then_bias(layer, x, weight, bias):
    # Match the BF16 rounding between the A100 convolution and bias addition.
    result = torch.nn.Conv3d._conv_forward(layer, x, weight, None)
    return result + bias.view(1, -1, 1, 1, 1)


def split_vae_bias(vae):
    for layer in vae.modules():
        if isinstance(layer, torch.nn.Conv3d) and layer.bias is not None:
            layer._conv_forward = MethodType(conv_then_bias, layer)


def load_pipeline(config):
    import peft.tuners.lora.model as lora
    from diffusers import QwenImageEditPlusPipeline

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    split_vae_bias(pipe.vae)
    pipe.enable_sequential_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    import accelerate.hooks

    from tianyi.models.qwen_image_edit_2511.infer import edit

    config = (
        Path(__file__).resolve().parents[3] / "models/qwen_image_edit_2511/config.json"
    )
    move = partial(accelerate.hooks.set_module_tensor_to_device, clear_cache=False)
    with patch.object(accelerate.hooks, "set_module_tensor_to_device", move):
        run_cli(load_pipeline, edit, config, __doc__)
