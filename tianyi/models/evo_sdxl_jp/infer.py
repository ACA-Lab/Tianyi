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

from tianyi.models.modelscope_files import download_files
from tianyi.models.sdxl_merge import load_weights, merge_unets
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    base = snapshot_download(**config["base"])
    japanese = download_files(**config["japanese"])
    architecture = UNet2DConditionModel.load_config(base, subfolder="unet")
    initial = [load_weights(source) for source in config["initial_unets"]]
    initial.append(
        load_file(japanese / "unet/diffusion_pytorch_model.fp16.safetensors")
    )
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

    encoder = CLIPTextModel.from_pretrained(
        japanese, subfolder="text_encoder", torch_dtype=torch.float16, variant="fp16"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        japanese, subfolder="tokenizer", use_fast=False
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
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
