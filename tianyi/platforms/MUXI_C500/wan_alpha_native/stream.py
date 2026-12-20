"""Run the 40 Wan-Alpha transformer blocks on one C500."""

import copy
import ctypes

import torch
from torch import nn

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.wan_alpha_native.projections import (
    project_patches,
    project_text,
)
from tianyi.platforms.MUXI_C500.wan_alpha_native.timestep import table

_stats = ctypes.CDLL("/opt/tianyi/wan-alpha-muxic500.so").layer_stats
_stats.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3
_stats.restype = None


def normalize(x, correction):
    stats = torch.empty((*x.shape[:-1], 2), dtype=torch.float32, device="cpu")
    _stats(
        x.numel() // x.size(-1), x.data_ptr(), stats.data_ptr(), correction.ctypes.data
    )
    return ((x.float() - stats[..., :1]) * stats[..., 1:]).bfloat16()


def align_first_block(block):
    correction = table("rsqrt")
    rows = None
    modulation = None

    def before_block(module, args, kwargs):
        nonlocal modulation
        modulation = (module.modulation.cpu().float() + kwargs["e"].cpu())[0]

    def norm(layer, args, native):
        nonlocal rows
        x = args[0].cpu().contiguous()
        result = normalize(x, correction)
        rounded = normalize(x, correction * 0)
        shift, scale = modulation[:2]

        def modulate(y):
            return (y[0].float() * (1 + scale) + shift).bfloat16()

        # Only reproject rows where normalization changes the BF16 input.
        target = modulate(result)
        changed = (target != modulate(native.cpu())) | (target != modulate(rounded))
        rows = changed.any(-1).nonzero().flatten()
        return result.to(native.device)

    def project(layer, args, native):
        if not rows.numel():
            return native
        ids = rows.to(native.device)
        x = args[0][0].index_select(0, ids).cpu().bfloat16()
        y = matmul(x, layer.weight.T) + layer.bias.cpu().float()
        native[0].index_copy_(0, ids, y.to(native))
        return native

    block.register_forward_pre_hook(before_block, with_kwargs=True)
    block.norm1.register_forward_hook(norm)
    for name in "qkv":
        getattr(block.self_attn, name).register_forward_hook(project)


class StreamedBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, **kwargs):
        # Keep the FP32 master on CPU and materialize just this block in BF16.
        block = copy.deepcopy(self.block).to(device=x.device, dtype=torch.bfloat16)
        return block(x, **kwargs)


def stream(model, device):
    for block in model.blocks:
        block.cross_attn.k.register_forward_hook(project_text)
        block.cross_attn.v.register_forward_hook(project_text)
    align_first_block(model.blocks[0])
    model.blocks = nn.ModuleList(StreamedBlock(block) for block in model.blocks)
    for name, layer in model.named_children():
        if name != "blocks":
            layer.to(device=device, dtype=torch.bfloat16)
    for layer in (model.text_embedding[0], model.text_embedding[2]):
        layer.register_forward_hook(project_text)
    model.patch_embedding.register_forward_hook(project_patches)
