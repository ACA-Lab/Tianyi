"""Run OmniDreams attention, RoPE and patch projection on one MLU."""

import torch
import torch.nn.functional as F


def single_rank_sdpa(query, key, value):
    return F.scaled_dot_product_attention(query, key, value)


def rope_in_place(x, frequencies, interleaved=False):
    batch, tokens, heads, width = x.shape
    if width % 2 or tuple(frequencies.shape) != (tokens, 1, 1, width):
        raise ValueError(
            "Expected an even head dimension and full-width [S,1,1,D] RoPE"
        )
    if x.device != frequencies.device:
        raise ValueError("RoPE activations and frequencies must share a device")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported eager RoPE dtype: {x.dtype}")
    if batch == 0 or tokens == 0 or heads == 0:
        return x
    half = width // 2
    if interleaved:
        angles = frequencies[:, 0, 0, ::2]
        first, second = x[..., ::2], x[..., 1::2]
    else:
        angles = frequencies[:, 0, 0, :half]
        first, second = x[..., :half], x[..., half:]
    angles = angles.float().unsqueeze(0).unsqueeze(2)
    cosine = angles.cos().to(x.dtype)
    sine = angles.sin().to(x.dtype)
    rotated_first = first * cosine - second * sine
    rotated_second = second * cosine + first * sine
    if interleaved:
        rotated = torch.stack((rotated_first, rotated_second), dim=-1).flatten(-2)
    else:
        rotated = torch.cat((rotated_first, rotated_second), dim=-1)
    return x.copy_(rotated)


def patchify(x, config, process_groups, flatten_thw):
    if process_groups and any(group is not None for group in process_groups):
        raise ValueError("OmniDreams MLU patchify requires a single rank")
    if config.patch_temporal != 1 or x.ndim != 6:
        raise ValueError("Expected [B,V,T,C,H,W] with temporal patch size 1")
    batch, views, frames, channels, height, width = x.shape
    patch = config.patch_spatial
    if height % patch or width % patch:
        raise ValueError("Spatial dimensions must be divisible by the patch size")
    rows, cols = height // patch, width // patch
    # Splitting one spatial dimension at a time keeps MLU tensors at rank seven.
    x = x.reshape(batch, views, frames, channels, rows, patch, width)
    x = x.permute(0, 1, 2, 4, 6, 3, 5).contiguous()
    x = x.reshape(batch, views, frames, rows, cols, patch, channels * patch)
    x = x.permute(0, 1, 2, 3, 4, 6, 5).contiguous()
    features = channels * patch * patch
    if flatten_thw:
        return x.reshape(batch, views, frames * rows * cols, features)
    return x.reshape(batch, views, frames, rows * cols, features)


def unpatchify(rows, cols, x, config, process_groups, flatten_thw):
    if process_groups and any(group is not None for group in process_groups):
        raise ValueError("OmniDreams MLU unpatchify requires a single rank")
    if config.patch_temporal != 1:
        raise ValueError("Expected temporal patch size 1")
    if flatten_thw:
        batch, views, tokens, features = x.shape
        if tokens % (rows * cols):
            raise ValueError("Token count disagrees with the patch grid")
        frames = tokens // (rows * cols)
    else:
        batch, views, frames, tokens, features = x.shape
        if tokens != rows * cols:
            raise ValueError("Spatial token count disagrees with the patch grid")
    patch = config.patch_spatial
    if features % (patch * patch):
        raise ValueError("Feature count disagrees with the patch size")
    channels = features // (patch * patch)
    x = x.reshape(batch, views, frames, rows, cols, channels * patch, patch)
    x = x.permute(0, 1, 2, 3, 5, 4, 6).contiguous()
    x = x.reshape(batch, views, frames, rows, channels, patch, cols * patch)
    x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous()
    return x.reshape(batch, views, frames, channels, rows * patch, cols * patch)
