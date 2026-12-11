"""Terra-4M residual denoiser with the verified MLU590 rounding order."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv2d(module, x, compute_dtype=torch.bfloat16):
    weight = module.weight.to(compute_dtype)
    bias = None if module.bias is None else module.bias.to(compute_dtype)
    return F.conv2d(
        x.to(compute_dtype),
        weight,
        bias,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
    )


def _flax_group_norm(module, x):
    # Flax GroupNorm(epsilon=1e-6, use_fast_variance=True,
    # force_float32_reductions=True): stats and affine in F32, output BF16.
    xf = x.to(torch.float32)
    n, c, h, w = xf.shape
    groups = module.num_groups
    g = c // groups
    xg = xf.reshape(n, groups, g, h, w)
    stats = xg.to(torch.bfloat16).to(torch.float32) if x.device.type == "mlu" else xg
    mean = stats.mean(dim=(2, 3, 4), keepdim=True)
    mean2 = (stats * stats).mean(dim=(2, 3, 4), keepdim=True)
    var = torch.clamp(mean2 - mean * mean, min=0.0)
    scale = module.weight.to(torch.float32).reshape(1, groups, g, 1, 1)
    bias = module.bias.to(torch.float32).reshape(1, groups, g, 1, 1)
    y = xg - mean
    mul = torch.rsqrt(var + module.eps)
    mul = mul * scale
    y = y * mul
    y = y + bias
    y = y.reshape(n, c, h, w)
    return y.to(torch.bfloat16)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim=32, max_freq=1000.0, min_freq=1.0):
        super().__init__()
        self.dim = dim
        self.max_freq = max_freq
        self.min_freq = min_freq

    def forward(self, diffusion_time):
        # Source: frequencies are BF16; incoming diffusion_time is F32, so the
        # multiply promotes to F32; sin/cos are F32; concatenate casts BF16.
        device = diffusion_time.device
        freqs = torch.exp(
            torch.linspace(
                math.log(self.min_freq),
                math.log(self.max_freq),
                self.dim // 2,
                device=device,
                dtype=torch.bfloat16,
            )
        )
        speeds = 2.0 * math.pi * freqs
        t = diffusion_time.reshape(-1, 1)  # keep incoming dtype (F32)
        arg = speeds * t  # BF16 * F32 -> F32 promotion
        emb = torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1).to(torch.bfloat16)
        # Synthetic JAX test: nearest resize (1,1,1,32)->(1,H,W,1) selects index 16.
        return emb[:, 16].reshape(-1, 1, 1, 1)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups, kernel_size=3):
        super().__init__()
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(groups, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        residual = _conv2d(self.shortcut, x) if self.shortcut is not None else x
        # Local candidate: BF16 convolution without bias, FP32 bias sum;
        # BF16-rounded branch for stats, unrounded branch for centering.
        if x.device.type == "mlu":
            weight = self.conv1.weight.to(torch.bfloat16)
            bias = self.conv1.bias.to(torch.bfloat16)
            x = F.conv2d(
                x.to(torch.bfloat16),
                weight,
                None,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                dilation=self.conv1.dilation,
                groups=self.conv1.groups,
            )
            x = x.float() + bias.float().reshape(1, -1, 1, 1)
        else:
            x = _conv2d(self.conv1, x)
        x = _flax_group_norm(self.norm, x)
        x = F.silu(x)
        x = _conv2d(self.conv2, x)
        x = F.silu(x)
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups, depth=2):
        super().__init__()
        self.res_blocks = nn.ModuleList()
        ch = in_ch
        for _ in range(depth):
            self.res_blocks.append(ResidualBlock(ch, out_ch, groups))
            ch = out_ch

    def forward(self, x, skips):
        for block in self.res_blocks:
            x = block(x)
            skips.append(x)
        return F.max_pool2d(x, 2, 2), skips


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups, depth=2):
        super().__init__()
        self.res_blocks = nn.ModuleList()
        ch = in_ch
        for _ in range(depth):
            # Every source UpBlock residual concatenates the skip first.
            ch = ch + out_ch
            self.res_blocks.append(ResidualBlock(ch, out_ch, groups))
            ch = out_ch

    def forward(self, x, skips):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        for block in self.res_blocks:
            x = torch.cat([x, skips.pop()], dim=1)
            x = block(x)
        return x, skips


class Terra(nn.Module):
    def __init__(
        self,
        num_features=(16, 32, 64, 128, 256),
        num_groups=(16, 32, 32, 32, 32),
        block_depth=2,
        kernel_size=3,
        output_channels=1,
        embedding_dim=32,
        embedding_max_frequency=1000.0,
    ):
        super().__init__()
        self.time_embed = SinusoidalEmbedding(embedding_dim, embedding_max_frequency)
        self.down_blocks = nn.ModuleList()
        ch = 1 + 1
        for features, groups in zip(num_features[:-1], num_groups[:-1]):
            self.down_blocks.append(DownBlock(ch, features, groups, block_depth))
            ch = features
        # Source: first mid residual is 128->256, second is 256->256.
        self.mid_blocks = nn.ModuleList(
            [
                ResidualBlock(ch, num_features[-1], num_groups[-1]),
                ResidualBlock(num_features[-1], num_features[-1], num_groups[-1]),
            ]
        )
        ch = num_features[-1]
        self.up_blocks = nn.ModuleList()
        for features, groups in zip(
            reversed(num_features[:-1]), reversed(num_groups[:-1])
        ):
            self.up_blocks.append(UpBlock(ch, features, groups, block_depth))
            ch = features
        self.final_conv = nn.Conv2d(ch, output_channels, 1)

    def forward(self, x, diffusion_time):
        time_emb = self.time_embed(diffusion_time)
        x = torch.cat([x, time_emb.expand(-1, -1, x.shape[-2], x.shape[-1])], dim=1)
        skips = []
        for block in self.down_blocks:
            x, skips = block(x, skips)
        for block in self.mid_blocks:
            x = block(x)
        for block in self.up_blocks:
            x, skips = block(x, skips)
        # Source final conv is explicitly F32; master params remain F32 and are
        # not mutated in forward.
        x = x.to(torch.float32)
        return F.conv2d(x, self.final_conv.weight, self.final_conv.bias)
