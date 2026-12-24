"""Run FLUX joint attention in BF16 on MLU590."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import FluxPipeline
from diffusers.models.transformers import transformer_flux
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_rope import rotary_tables

native_attention = F.scaled_dot_product_attention


def joint_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if (
        query.device.type != "mlu"
        or query.ndim != 4
        or query.shape[1] != 24
        or query.shape[-1] != 128
        or query.shape[-2] < 1024
        or attn_mask is not None
        or dropout_p
        or is_causal
        or enable_gqa
    ):
        return native_attention(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    # Split only the queries so each softmax still covers every text and image key.
    if scale is None:
        scale = query.size(-1) ** -0.5
    keys = key.transpose(-1, -2)
    blocks = []
    for part in query.split(512, dim=-2):
        scores = torch.matmul(part, keys) * scale
        blocks.append(torch.matmul(scores.softmax(-1), value))
    return torch.cat(blocks, dim=-2)


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    bases = Path(__file__).resolve().parents[2] / "models/lora_bases.json"
    checkpoint = json.loads(bases.read_text())["flux_1_dev"]["checkpoint"]
    pipe = FluxPipeline.from_pretrained(
        download_files(**checkpoint), torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="author"
    )
    pipe.set_adapters(["author"], adapter_weights=[config["adapter_scale"]])
    return pipe.to("mlu:0")


def run(config, description):
    rotary = transformer_flux.get_1d_rotary_pos_embed
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    F.scaled_dot_product_attention = joint_attention
    try:
        run_cli(load_pipeline, config, description)
    finally:
        F.scaled_dot_product_attention = native_attention
        transformer_flux.get_1d_rotary_pos_embed = rotary
