"""Generate ukiyo-e images with Sakana AI's four-way SDXL merge and LoRA."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer, CLIPTextModelWithProjection

from tianyi.models.sdxl_merge import load_weights, merge_unets
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    base = snapshot_download(**config["base"])
    japanese = snapshot_download(**config["japanese_clip"])
    sources = [load_weights(source, device=device) for source in config["unets"]]
    merged = merge_unets(sources, config["mix"])
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    architecture = UNet2DConditionModel.load_config(base, subfolder="unet")
    unet = UNet2DConditionModel.from_config(architecture).to(device)
    unet.load_state_dict(merged)
    del merged

    encoder = CLIPTextModelWithProjection.from_pretrained(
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
        variant="fp16",
        local_files_only=True,
    )
    lora = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(lora.parent, weight_name=lora.name, local_files_only=True)
    pipe.fuse_lora(lora_scale=1.0)
    return pipe.to(device, dtype=torch.float16)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
