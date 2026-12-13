"""Load SD 1.5 LoRAs with the pinned ModelScope Diffusers base."""

import json
from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda:0"):
    source = json.loads(Path(__file__).with_suffix(".json").read_text())
    base = download_files(**source)
    vae = Float32Decoder.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        base,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        local_files_only=True,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    pipe.scheduler = PNDMScheduler.from_config(config["scheduler"])
    pipe.vae.float()
    return pipe.to(device)
