"""Generate images with the JujoHotaru Comic 1 eye LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli


def fp16_group_norm(value, weight, bias, groups, eps):
    batch, channels, _, _ = value.shape
    grouped = value.float().reshape(batch, groups, -1)
    mean = grouped.mean(dim=-1)
    variance = ((grouped - mean.unsqueeze(-1)) ** 2).mean(dim=-1)
    # The validated UNet path stores the group statistics and epsilon in FP16.
    eps = torch.tensor(eps, dtype=torch.float16, device=value.device).float()
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    mean = mean.repeat_interleave(channels // groups).reshape(batch, channels, 1, 1)
    inv_std = inv_std.repeat_interleave(channels // groups).reshape(
        batch, channels, 1, 1
    )
    scale = inv_std * weight.float().reshape(1, channels, 1, 1)
    offset = bias.float().reshape(1, channels, 1, 1) - scale * mean
    return (value.float() * scale + offset).to(value.dtype)


def group_norm(module, forward, value):
    if (
        value.device.type == "mlu"
        and value.dtype == torch.float16
        and value.ndim == 4
        and module.weight is not None
        and module.bias is not None
        and module.weight.dtype == value.dtype
        and module.bias.dtype == value.dtype
    ):
        return fp16_group_norm(
            value, module.weight, module.bias, module.num_groups, module.eps
        )
    return forward(value)


def load_pipeline(config):
    from diffusers import StableDiffusionPipeline
    from huggingface_hub import hf_hub_download
    from transformers import CLIPImageProcessor

    from tianyi.models.autoencoder import Float32Decoder
    from tianyi.models.modelscope_files import download_files

    base = download_files(**config["base"])
    vae = Float32Decoder.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    vae.register_to_config(force_upcast=False)
    feature_extractor = CLIPImageProcessor.from_pretrained(
        base, subfolder="feature_extractor", local_files_only=True
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        base,
        vae=vae,
        feature_extractor=feature_extractor,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="hotaru_comic1"
    )
    pipe.set_adapters(["hotaru_comic1"], adapter_weights=[1.0])
    pipe.vae.float()
    pipe.to("mlu:0")
    for module in pipe.unet.modules():
        if isinstance(module, torch.nn.GroupNorm):
            module.forward = partial(group_norm, module, module.forward)
    return pipe


def main():
    for backend in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = (
        Path(__file__).resolve().parents[3] / "models/jujohotaru_comic_eye/config.json"
    )
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
