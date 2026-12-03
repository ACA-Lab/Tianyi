"""Load the shared Wan-Fun tokenizer, text encoder, VAE and flow scheduler."""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from transformers import AutoTokenizer
from videox_fun.models import WanT5EncoderModel
from videox_fun.utils.utils import filter_kwargs


def load_components(root, settings, vae_class):
    vae_options = settings["vae_kwargs"]
    vae = vae_class.from_pretrained(
        str(root / vae_options["vae_subpath"]), additional_kwargs=vae_options
    ).to(torch.bfloat16)
    text_options = settings["text_encoder_kwargs"]
    tokenizer = AutoTokenizer.from_pretrained(root / text_options["tokenizer_subpath"])
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(root / text_options["text_encoder_subpath"]),
        additional_kwargs=text_options,
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16,
    ).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, settings["scheduler_kwargs"])
    )
    return {
        "vae": vae,
        "tokenizer": tokenizer,
        "text_encoder": text_encoder,
        "scheduler": scheduler,
    }
