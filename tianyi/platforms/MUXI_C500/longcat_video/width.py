"""Run LongCat's two context-parallel width slices on one C500."""

from types import MethodType

import torch
import torch.nn.functional as F
from longcat_video.modules.blocks import modulate_fp32
from longcat_video.modules.rope_3d import rotate_half


def split_width(x, grid):
    batch, _, channels = x.shape
    halves = x.view(batch, *grid, channels).chunk(2, dim=3)
    return [half.reshape(batch, -1, channels).contiguous() for half in halves]


def join_width(halves, grid):
    frames, height, width = grid
    batch, _, channels = halves[0].shape
    shape = (batch, frames, height, width // 2, channels)
    return torch.cat([x.view(shape) for x in halves], dim=3).flatten(1, 3)


def project_qkv(attention, x, positions):
    batch, tokens, _ = x.shape
    qkv = attention.qkv(x).view(
        batch, tokens, 3, attention.num_heads, attention.head_dim
    )
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    angles = positions.reshape(1, 1, tokens, -1).to(x.device, torch.float32)
    cos, sin = angles.cos(), angles.sin()

    def rotate(tensor):
        value = tensor.float()
        return (value * cos + rotate_half(value) * sin).to(tensor.dtype)

    return rotate(attention.q_norm(q)), rotate(attention.k_norm(k)), v


def self_attention(attention, halves, grid):
    # RoPE coordinates refer to the whole frame, including the right half.
    attention.rope_3d.register_grid_size(grid)
    positions = attention.rope_3d.freqs_dict[grid].view(*grid, -1).chunk(2, dim=2)
    left, right = [project_qkv(attention, x, pos) for x, pos in zip(halves, positions)]
    # Each rank sees both token sequences for half of the attention heads.
    heads = []
    for i in range(2):
        qkv = [
            torch.cat((a.chunk(2, 1)[i], b.chunk(2, 1)[i]), dim=2)
            for a, b in zip(left, right)
        ]
        heads.append(attention._process_attn(*qkv, grid))
    outputs = []
    for i in range(2):
        tokens = torch.cat([part.chunk(2, 2)[i] for part in heads], dim=1)
        outputs.append(attention.proj(tokens.transpose(1, 2).reshape_as(halves[i])))
    return outputs


def forward_block(self, x, y, t, lengths, grid, *_):
    halves = split_width(x, grid)
    batch, tokens, channels = halves[0].shape
    shape = (batch, grid[0], tokens // grid[0], channels)
    with torch.autocast(x.device.type, enabled=False):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            self.adaLN_modulation(t).unsqueeze(2).chunk(6, -1)
        )

    def modulate(norm, value, offset, gain):
        return modulate_fp32(norm, value.view(shape), offset, gain).reshape_as(value)

    def residual(value, update, weight):
        with torch.autocast(x.device.type, enabled=False):
            return (value + (weight * update.view(shape)).reshape_as(value)).to(
                value.dtype
            )

    inputs = [modulate(self.mod_norm_attn, half, shift, scale) for half in halves]
    outputs = []
    for half, update in zip(halves, self_attention(self.attn, inputs, grid)):
        hidden = residual(half, update, gate)
        hidden = hidden + self.cross_attn(
            self.pre_crs_attn_norm(hidden), y, lengths, num_cond_latents=0, shape=grid
        )
        ff = self.ffn(modulate(self.mod_norm_ffn, hidden, ff_shift, ff_scale))
        outputs.append(residual(hidden, ff, ff_gate))
    return join_width(outputs, grid)


def time_linear(self, x):
    # The author computes time and AdaLN in FP32 while storing weights in BF16.
    return F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype))


def configure(dit):
    for block in dit.blocks:
        block.forward = MethodType(forward_block, block)
    groups = [dit.t_embedder.mlp, dit.final_layer.adaLN_modulation]
    groups.extend(block.adaLN_modulation for block in dit.blocks)
    for group in groups:
        for layer in group:
            if isinstance(layer, torch.nn.Linear):
                layer.forward = MethodType(time_linear, layer)

    project = dit.final_layer.forward

    def project_halves(x, t, grid):
        parts = [project(half, t, grid) for half in split_width(x, grid)]
        return join_width(parts, grid)

    dit.final_layer.forward = project_halves
