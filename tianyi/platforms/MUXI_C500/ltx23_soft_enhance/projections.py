"""LTX-2.3 video projections with the A100 BF16 accumulation order."""

import json
from functools import lru_cache
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from safetensors import safe_open

from tianyi.platforms.MUXI_C500._matmul import matmul

ROOT = Path(__file__).resolve().parent
WORKFLOW = json.loads(
    (ROOT.parents[2] / "models/ltx23_soft_enhance/workflow.json").read_text()
)
# FP32 coefficients of the 256-channel A100 timestep embedding.
FREQUENCIES = torch.tensor(
    json.loads((ROOT / "frequencies.json").read_text()),
    dtype=torch.float32,
    device="cpu",
)


def time_basis(timestep):
    phase = timestep.float().cpu()[:, None] * FREQUENCIES
    return torch.cat([phase.cos(), phase.sin()], dim=1).to(timestep.device)


@lru_cache
def modulation_weights(name):
    # Resident weights have already been cast to FP16. Merge from the BF16
    # checkpoint for the video and prompt modulation layers.
    base = WORKFLOW["1"]["inputs"]
    lora = WORKFLOW["2"]["inputs"]
    checkpoint = folder_paths.get_full_path_or_raise("checkpoints", base["ckpt_name"])
    adapter = folder_paths.get_full_path_or_raise("loras", lora["lora_name"])
    prefix = f"diffusion_model.{name}."
    with safe_open(checkpoint, framework="pt", device="cpu") as model:
        weight = model.get_tensor("model." + prefix + "weight").clone()
        bias = model.get_tensor("model." + prefix + "bias")
    with safe_open(adapter, framework="pt", device="cpu") as model:
        up = model.get_tensor(prefix + "lora_B.weight")
        down = model.get_tensor(prefix + "lora_A.weight")
        for block, factor in zip(weight.split(4096), up.split(4096), strict=True):
            block.add_(matmul(factor, down).bfloat16() * lora["strength_model"])
    return weight, bias


def project(x, weight, bias):
    y = matmul(x.flatten(0, -2), weight.T)
    y = (y + bias.cpu().float()).bfloat16()
    return y.reshape(*x.shape[:-1], -1).to(x.device)


def patchify(x, weight, bias):
    y = matmul(x.flatten(0, -2), weight.T)
    # Video rounds before adding the bias. Audio keeps the FP32 accumulator.
    if weight.size(0) == 4096:
        y = y.bfloat16().float()
    return (y + bias.cpu().float()).bfloat16().reshape(*x.shape[:-1], -1).to(x.device)


def gate(x, weight, bias):
    # Each head combines eight independent 512-channel partial products.
    parts = matmul(
        x.flatten(0, 1).reshape(-1, 8, 512).transpose(0, 1),
        weight.T.reshape(8, 512, -1),
    )
    logits = sum(parts.unbind()).bfloat16() + bias.cpu()
    return logits.reshape(*x.shape[:-1], -1).to(x.device)


def video_modulation(module, inputs, output):
    return project(inputs[0], *modulation_weights("adaln_single.linear"))


def prompt_modulation(module, inputs, output):
    x = time_basis(inputs[0].cpu()).bfloat16()
    for name in (
        "emb.timestep_embedder.linear_1",
        "emb.timestep_embedder.linear_2",
        "linear",
    ):
        weights = modulation_weights("prompt_adaln_single." + name)
        x = project(x, *weights)
        if name != "linear":
            x = F.silu(x)
    return x.to(output[0].device), output[1]
