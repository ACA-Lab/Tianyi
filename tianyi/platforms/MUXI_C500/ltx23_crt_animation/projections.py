"""Match the BF16 projection and reduction order of the LTX video branch."""

from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul


@lru_cache
def table(key):
    path = Path("/assets/ltx23-crt.npz")
    if not path.is_file():
        path = Path("/workspace/outputs/ltx23-crt.npz")
    with np.load(path) as arrays:
        return torch.from_numpy(arrays[key])


def time_embedding(t):
    phase = t.detach().cpu().float()[:, None] * table("frequency")
    return torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()


def normalize_video(x, scale, shift):
    # The A100 kernel accumulates 32 squares per lane, then reduces four warps.
    value = x.float().cpu()
    squares = value.square().reshape(-1, 8, 128, 4).transpose(1, 2).reshape(-1, 128, 32)
    sums = squares[:, :, 0]
    for i in range(1, 32):
        sums = sums + squares[:, :, i]

    def reduce_pairs(tensor):
        while tensor.size(-1) > 1:
            left, right = tensor.chunk(2, dim=-1)
            tensor = left + right
        return tensor[..., 0]

    mean = reduce_pairs(reduce_pairs(sums.reshape(-1, 4, 32))) / 4096 + 1e-6
    index = (mean.view(torch.int32) - (127 << 23)) & 0xFFFFFF
    inv = mean.double().rsqrt().float()
    inv.view(torch.int32).add_(table("rsqrt")[index].int())
    normalized = (value * inv.view(*x.shape[:-1], 1)).bfloat16()
    return (normalized * (1 + scale.cpu().bfloat16()) + shift.cpu().bfloat16()).to(x)


def patch_weight(weight, patch):
    # The resident input projection merges the distilled adapter in FP16.
    strength, adapter = patch[:2]
    up, down = adapter.weights[:2]
    delta = up.cpu().float() @ down.cpu().float()
    return (weight.cpu().half() + (delta * strength).half()).bfloat16()


def input_projection(layer, x):
    from comfy.ops import CastBiasWeightContext, run_every_op

    def project(weight, bias):
        out = matmul(x.reshape(-1, 128), weight.T)
        if weight.size(0) == 4096:
            out = out.bfloat16().float()
        return (out + bias.cpu().float()).reshape(*x.shape[:-1], -1).to(x)

    run_every_op()
    if layer.comfy_cast_weights or layer.weight_function or layer.bias_function:
        with CastBiasWeightContext(layer, x, offloadable=True) as (weight, bias):
            return project(weight, bias)
    return project(layer.weight, layer.bias)


def read_weights(folder, filename, *keys):
    import folder_paths

    path = folder_paths.get_full_path_or_raise(folder, filename)
    with safe_open(path, framework="pt", device="cpu") as tensors:
        return [tensors.get_tensor(key) for key in keys]


@lru_cache
def merged(name):
    prefix = f"diffusion_model.{name}."
    weight, bias = read_weights(
        "checkpoints",
        "ltx-2.3-22b-dev.safetensors",
        "model." + prefix + "weight",
        "model." + prefix + "bias",
    )
    weight = weight.clone()
    adapters = [("ltx-2.3-22b-distilled-lora-384-1.1.safetensors", 0.5)]
    if name.startswith("transformer_blocks.0.attn1."):
        adapters.append(("crtanim_10000.safetensors", 0.7))
    for filename, strength in adapters:
        down, up = read_weights(
            "loras", filename, prefix + "lora_A.weight", prefix + "lora_B.weight"
        )
        for rows, block in zip(weight.split(1024), up.split(1024)):
            rows.add_(matmul(block, down).bfloat16() * strength)
    return weight, bias


def project(name, x):
    weight, bias = merged(name)
    flat = x.reshape(-1, x.size(-1))
    parts = [
        (matmul(flat, rows.T) + b.float()).bfloat16()
        for rows, b in zip(weight.split(4096), bias.split(4096))
    ]
    return torch.cat(parts, dim=-1).reshape(*x.shape[:-1], -1)


def video_linear(name, layer, args, output):
    return project(name, args[0]).to(output)


def audio_linear(layer, args, output):
    from comfy.ops import CastBiasWeightContext

    def project_audio(weight, bias):
        parts = [
            matmul(x, w.T) for x, w in zip(args[0].chunk(4, 1), weight.chunk(4, 1))
        ]
        return (torch.stack(parts).bfloat16().sum(0) + bias.cpu()).to(output)

    if layer.comfy_cast_weights or layer.weight_function or layer.bias_function:
        with CastBiasWeightContext(layer, args[0], offloadable=True) as (weight, bias):
            return project_audio(weight, bias)
    return project_audio(layer.weight, layer.bias)


def prompt_embedding(layer, args, output):
    x = time_embedding(args[0])
    for name in (
        "emb.timestep_embedder.linear_1",
        "emb.timestep_embedder.linear_2",
        "linear",
    ):
        x = project("prompt_adaln_single." + name, x)
        if name != "linear":
            x = F.silu(x)
    return x.to(output[0]), output[1]


def install(model):
    def time_projection(layer, args, output):
        return time_embedding(args[0]).to(output)

    video = model.adaln_single
    video.emb.time_proj.register_forward_hook(time_projection)
    for name in (
        "emb.timestep_embedder.linear_1",
        "emb.timestep_embedder.linear_2",
        "linear",
    ):
        video.get_submodule(name).register_forward_hook(
            partial(video_linear, "adaln_single." + name)
        )
    model.audio_adaln_single.emb.timestep_embedder.linear_1.register_forward_hook(
        audio_linear
    )
    model.prompt_adaln_single.register_forward_hook(prompt_embedding)
    for block in model.transformer_blocks:
        for branch in (
            "audio_attn1",
            "audio_attn2",
            "audio_to_video_attn",
            "video_to_audio_attn",
        ):
            getattr(block, branch).audio_attention = True
    first = model.transformer_blocks[0]
    first.align_video_rms = True
    for key in "qkv":
        name = "to_" + key
        getattr(first.attn1, name).register_forward_hook(
            partial(video_linear, "transformer_blocks.0.attn1." + name)
        )
