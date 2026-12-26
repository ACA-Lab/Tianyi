"""Run FLUX joint attention in BF16 on MLU590."""

import json
from functools import partial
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


def scaled_attention(query, key, value, scale):
    # Scale inside the dot product to avoid rounding the unscaled BF16 logits.
    keys = key.flatten(0, 1).transpose(1, 2)
    values = value.flatten(0, 1)
    blocks = []
    for part in query.flatten(0, 1).split(512, dim=1):
        scores = torch.baddbmm(
            query.new_empty((1, 1, 1)), part, keys, beta=0.0, alpha=scale
        )
        blocks.append(torch.bmm(scores.softmax(-1), values))
    return torch.cat(blocks, dim=1).view(query.shape)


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
    kernel=None,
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
    if kernel is not None:
        return kernel(query, key, value, scale)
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
    if "checkpoint" in config:
        from tianyi.models.flux_checkpoint import load_pipeline as load_checkpoint

        return load_checkpoint(config, device="mlu:0")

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
    pipe.to("mlu:0")
    if config.get("fuse_lora"):
        # Merge on the card to keep the adapter delta in BF16.
        pipe.fuse_lora()
        pipe.unload_lora_weights()
    return pipe


def run(config, description, *, fuse_scale=False, loader=load_pipeline, kernel=None):
    rotary = transformer_flux.get_1d_rotary_pos_embed
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    if fuse_scale:
        kernel = scaled_attention
    F.scaled_dot_product_attention = partial(joint_attention, kernel=kernel)
    try:
        run_cli(loader, config, description)
    finally:
        F.scaled_dot_product_attention = native_attention
        transformer_flux.get_1d_rotary_pos_embed = rotary
