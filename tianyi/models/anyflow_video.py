"""Load the AnyFlow transformer, scheduler and Wan text encoder from one checkpoint."""

import torch
from diffusers import AutoencoderKLWan
from far.models.transformer_far_wan_model import FAR_Wan_Transformer3DModel
from far.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, UMT5EncoderModel


def load_components(
    config,
    pipeline_class,
    *,
    dtype=torch.bfloat16,
    vae_dtype=torch.bfloat16,
    text_encoder_dtype=None,
    use_fast_tokenizer=True,
):
    checkpoint = snapshot_download(**config["checkpoint"])
    transformer = FAR_Wan_Transformer3DModel.from_pretrained(
        checkpoint, subfolder="transformer", torch_dtype=dtype
    )
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=vae_dtype
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        checkpoint,
        subfolder="text_encoder",
        torch_dtype=text_encoder_dtype or dtype,
    )
    return pipeline_class(
        transformer=transformer,
        vae=vae,
        scheduler=FlowMapDiscreteScheduler.from_pretrained(
            checkpoint, subfolder="scheduler"
        ),
        tokenizer=AutoTokenizer.from_pretrained(
            checkpoint, subfolder="tokenizer", use_fast=use_fast_tokenizer
        ),
        text_encoder=text_encoder,
    )
