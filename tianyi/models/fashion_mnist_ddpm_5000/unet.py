"""U-Net architecture for the Fashion-MNIST DDPM checkpoint."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        embeddings = math.log(10000) / (half - 1)
        embeddings = torch.exp(
            torch.arange(half, device=time.device, dtype=torch.float32) * -embeddings
        )
        embeddings = time[:, None].float() * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int, dim_out: int, time_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim_out * 2))
        self.conv1 = nn.Conv2d(dim, dim_out, 3, padding=1)
        self.norm1 = nn.GroupNorm(1, dim_out)
        self.conv2 = nn.Conv2d(dim_out, dim_out, 3, padding=1)
        self.norm2 = nn.GroupNorm(1, dim_out)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        scale, shift = self.mlp(time_emb).chunk(2, dim=1)
        h = h * (scale[:, :, None, None] + 1) + shift[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.res_conv(x)


class LinearAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        hidden = heads * dim_head
        self.heads = heads
        self.scale = dim_head**-0.5
        self.to_qkv = nn.Conv2d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv2d(hidden, dim, 1), nn.GroupNorm(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q = q.reshape(b, self.heads, -1, h * w).softmax(dim=-2) * self.scale
        k = k.reshape(b, self.heads, -1, h * w).softmax(dim=-1)
        v = v.reshape(b, self.heads, -1, h * w)
        context = torch.einsum("bhdn,bhen->bhde", k, v)
        out = torch.einsum("bhde,bhdn->bhen", context, q).reshape(b, -1, h, w)
        return self.to_out(out)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        hidden = heads * dim_head
        self.heads = heads
        self.scale = dim_head**-0.5
        self.to_qkv = nn.Conv2d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q = q.reshape(b, self.heads, -1, h * w) * self.scale
        k = k.reshape(b, self.heads, -1, h * w)
        v = v.reshape(b, self.heads, -1, h * w)
        similarity = torch.einsum("bhdn,bhdm->bhnm", q, k).softmax(dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", similarity, v).reshape(b, -1, h, w)
        return self.to_out(out)


def downsample(dim: int, dim_out: int) -> nn.Module:
    return nn.Conv2d(dim, dim_out, 4, stride=2, padding=1)


def upsample(dim: int, dim_out: int) -> nn.Module:
    return nn.ConvTranspose2d(dim, dim_out, 4, stride=2, padding=1)


class FashionDDPMUNet(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (128, 256, 512)
        time_dim = 128
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(32),
            nn.Linear(32, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.conv1 = nn.Conv2d(1, 128, 7, padding=3)
        self.downsample_blocks = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(
            zip(channels, channels[1:] + (channels[-1],))
        ):
            last = index == len(channels) - 1
            self.downsample_blocks.append(
                nn.ModuleList(
                    [
                        ResnetBlock(dim_in, dim_in, time_dim),
                        ResnetBlock(dim_in, dim_in, time_dim),
                        nn.GroupNorm(1, dim_in),
                        LinearAttention(dim_in) if index > 0 else nn.Identity(),
                        nn.Conv2d(dim_in, dim_out, 3, padding=1)
                        if last
                        else downsample(dim_in, dim_out),
                    ]
                )
            )
        self.middle_block1 = ResnetBlock(512, 512, time_dim)
        self.middle_norm = nn.GroupNorm(1, 512)
        self.middle_attention = Attention(512)
        self.middle_block2 = ResnetBlock(512, 512, time_dim)
        self.upsample_blocks = nn.ModuleList()
        reversed_channels = (512, 256, 128)
        for index, (dim_in, dim_out) in enumerate(
            zip(reversed_channels, reversed_channels[1:] + (reversed_channels[-1],))
        ):
            last = index == len(reversed_channels) - 1
            self.upsample_blocks.append(
                nn.ModuleList(
                    [
                        ResnetBlock(dim_in * 2, dim_in, time_dim),
                        ResnetBlock(dim_in * 2, dim_in, time_dim),
                        nn.GroupNorm(1, dim_in),
                        LinearAttention(dim_in) if index < 2 else nn.Identity(),
                        nn.Conv2d(dim_in, dim_out, 3, padding=1)
                        if last
                        else upsample(dim_in, dim_out),
                    ]
                )
            )
        self.final_conv = nn.Conv2d(256, 1, 1)

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        embed, linear, activate, project = self.time_mlp
        time_emb = project(activate(linear(embed(time).to(x.dtype))))
        x = self.conv1(x)
        residual = x
        skips = []
        for block1, block2, norm, attention, down in self.downsample_blocks:
            x = block1(x, time_emb)
            skips.append(x)
            x = block2(x, time_emb)
            x = x + attention(norm(x))
            skips.append(x)
            x = down(x)
        x = self.middle_block1(x, time_emb)
        x = x + self.middle_attention(self.middle_norm(x))
        x = self.middle_block2(x, time_emb)
        for block1, block2, norm, attention, up in self.upsample_blocks:
            x = block1(torch.cat((x, skips.pop()), dim=1), time_emb)
            x = block2(torch.cat((x, skips.pop()), dim=1), time_emb)
            x = x + attention(norm(x))
            x = up(x)
        return self.final_conv(torch.cat((x, residual), dim=1))
