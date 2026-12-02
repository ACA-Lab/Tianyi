"""Merge Musubi LoRA matrices and direct bias and normalization deltas into Wan."""

import re

import torch
from safetensors.torch import load_file


def target_module(base: str) -> str:
    if base == "lora_unet_patch_embedding":
        return "patch_embedding"
    if base == "lora_unet_head_head":
        return "proj_out"
    m = re.fullmatch(r"lora_unet_(text|time)_embedding_([02])", base)
    if m:
        stem = "text_embedder" if m.group(1) == "text" else "time_embedder"
        return f"condition_embedder.{stem}.linear_{1 if m.group(2) == '0' else 2}"
    if base == "lora_unet_time_projection_1":
        return "condition_embedder.time_proj"
    m = re.fullmatch(
        r"lora_unet_blocks_(\d+)_(self_attn|cross_attn)_(q|k|v|o|norm_q|norm_k)", base
    )
    if m:
        block, kind, component = m.groups()
        attn = "attn1" if kind == "self_attn" else "attn2"
        component = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}.get(
            component, component
        )
        return f"blocks.{block}.{attn}.{component}"
    m = re.fullmatch(r"lora_unet_blocks_(\d+)_ffn_([02])", base)
    if m:
        block, layer = m.groups()
        return f"blocks.{block}.ffn.net.{layer}{'.proj' if layer == '0' else ''}"
    m = re.fullmatch(r"lora_unet_blocks_(\d+)_norm3", base)
    if m:
        # Original Wan/ComfyUI norm3 is the cross-attention norm;
        # Diffusers names the same affine module norm2.
        return f"blocks.{m.group(1)}.norm2"
    raise KeyError(f"unknown source module: {base}")


@torch.no_grad()
def merge_adapter(transformer, path):
    tensors = load_file(path, device="cpu")
    parameters = dict(transformer.named_parameters())
    suffixes = (
        "_lora_down_weight.alpha",
        "_lora_down_weight",
        "_lora_up_weight",
        "_diff_b",
        "_diff",
    )
    groups = {}
    for name, tensor in tensors.items():
        for suffix in suffixes:
            if name.endswith(suffix):
                groups.setdefault(name.removesuffix(suffix), {})[suffix] = tensor
                break
        else:
            raise ValueError(f"Unsupported CausVid tensor {name}")

    for source, deltas in sorted(groups.items()):
        target = target_module(source)
        if "_lora_down_weight" in deltas:
            down = deltas.pop("_lora_down_weight")
            up = deltas.pop("_lora_up_weight")
            scale = deltas.pop("_lora_down_weight.alpha").item() / down.shape[0]
            weight = parameters[f"{target}.weight"]
            delta = up.float() @ down.float()
            weight.add_(delta.to(weight), alpha=scale)
        for suffix, field in (("_diff_b", "bias"), ("_diff", "weight")):
            if suffix in deltas:
                weight = parameters[f"{target}.{field}"]
                weight.add_(deltas.pop(suffix).to(weight))
        if deltas:
            raise ValueError(f"Incomplete CausVid tensors for {source}: {list(deltas)}")
