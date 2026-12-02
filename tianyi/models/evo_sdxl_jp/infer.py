"""Build Sakana AI's EvoSDXL-JP merge on CPU and generate images on CUDA."""

from pathlib import Path

import torch
from diffusers import (
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.loaders import LoraLoaderMixin
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, CLIPTextModel

from tianyi.models.text_to_image import run_cli


def load_weights(source):
    path = hf_hub_download(**source)
    if path.endswith(".safetensors"):
        return load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def merge_unets(sources, mix):
    coefficients = {group: torch.tensor(values) for group, values in mix.items()}
    merged = {}
    for key in list(sources[0]):
        group = (
            "attention"
            if any(name in key for name in ("to_k", "to_q", "to_v", "to_out.0"))
            else "convolution"
        )
        stacked = torch.stack([source.pop(key) for source in sources])
        weights = coefficients[group].view((-1,) + (1,) * (stacked.ndim - 1))
        merged[key] = (stacked * weights).sum(dim=0)
    return merged


def load_pipeline(config, device="cuda:0"):
    roots = {
        name: snapshot_download(**source)
        for name, source in config["components"].items()
    }
    architecture = UNet2DConditionModel.load_config(roots["base"], subfolder="unet")
    initial = [load_weights(source) for source in config["initial_unets"]]
    unet = UNet2DConditionModel.from_config(architecture)
    unet.load_state_dict(merge_unets(initial, config["initial_mix"]))

    lora = Path(hf_hub_download(**config["lora"]))
    state, alphas = LoraLoaderMixin.lora_state_dict(
        str(lora.parent), weight_name=lora.name
    )
    LoraLoaderMixin.load_lora_into_unet(state, alphas, unet)
    unet.fuse_lora(lora_scale=config["lora_scale"])
    unet.unload_lora()
    del state

    lightning = [load_weights(source) for source in config["lightning_unets"]]
    lightning.append(unet.state_dict())
    del unet
    merged = merge_unets(lightning, config["lightning_mix"])
    unet = UNet2DConditionModel.from_config(architecture)
    unet.load_state_dict(merged)
    del merged

    japanese = roots["japanese_clip"]
    encoder = CLIPTextModel.from_pretrained(
        japanese, subfolder="text_encoder", torch_dtype=torch.float16, variant="fp16"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        japanese, subfolder="tokenizer", use_fast=False
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        roots["base"],
        unet=unet,
        text_encoder=encoder,
        tokenizer=tokenizer,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    return pipe.to(device, dtype=torch.float16)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
