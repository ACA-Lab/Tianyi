"""Run the Terra Flax weights with PyTorch convolutions on C500."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from flax.traverse_util import flatten_dict


def silu(x):
    # XLA rounds each intermediate in the sigmoid to BF16.
    exp = torch.exp(-x.float()).bfloat16()
    denominator = (1.0 + exp.float()).bfloat16()
    sigmoid = (1.0 / denominator.float()).bfloat16()
    return (x.float() * sigmoid.float()).bfloat16()


class Terra:
    def __init__(self, params, config, device):
        self.depth = config["block_depth"]
        self.stages = list(
            zip(config["num_features"], config["num_groups"], strict=True)
        )
        self.weights = {}
        for name, array in flatten_dict(params, sep=".").items():
            layer, key = name.rsplit(".", 1)
            value = torch.from_numpy(np.array(array)).to(device)
            if ".Conv_" in layer:
                value = value.bfloat16()
            if key == "kernel":
                value = value.permute(3, 2, 0, 1).contiguous()
            self.weights.setdefault(layer, {})[key] = value.float()

        frequencies = (
            torch.linspace(
                0,
                math.log(config["embedding_max_frequency"]),
                config["embedding_dim"] // 2,
                device=device,
            )
            .bfloat16()
            .exp()
        )
        self.speeds = 2.0 * math.pi * frequencies

    def conv(self, path, x):
        layer = self.weights[path]
        kernel = layer["kernel"]
        if path != "Conv_0":
            x = x.bfloat16()
        y = F.conv2d(x.float(), kernel, padding=kernel.shape[-1] // 2)
        y = y + layer["bias"].view(1, -1, 1, 1)
        # The projection joins the residual before the next BF16 rounding.
        return y if kernel.shape[-1] == 1 else y.bfloat16()

    def group_norm(self, path, x, groups):
        n, channels, height, width = x.shape
        grouped = x.float().reshape(n, groups, channels // groups, height, width)
        axes = (2, 3, 4)
        mean = grouped.mean(axes, keepdim=True)
        variance = (
            grouped.square().mean(axes, keepdim=True) - mean.square()
        ).clamp_min(0)
        layer = self.weights[path]
        shape = (1, groups, channels // groups, 1, 1)
        scale = torch.rsqrt(variance + 1e-6) * layer["scale"].view(shape)
        y = (grouped - mean) * scale + layer["bias"].view(shape)
        return y.reshape_as(x).bfloat16()

    def residual(self, path, x, channels, groups):
        project = x.shape[1] != channels
        skip = self.conv(f"{path}.Conv_0", x) if project else x
        index = int(project)
        x = self.conv(f"{path}.Conv_{index}", x)
        x = silu(self.group_norm(f"{path}.GroupNorm_0", x, groups))
        x = silu(self.conv(f"{path}.Conv_{index + 1}", x))
        return (x + skip).bfloat16()

    def __call__(self, image, time):
        # Flax resizes the time embedding to one channel by nearest neighbor.
        angles = self.speeds * time
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1).bfloat16()
        mid = embedding.shape[-1] // 2
        channel = embedding[..., mid : mid + 1].expand_as(image)
        x = torch.cat((image, channel), dim=-1).permute(0, 3, 1, 2)
        skips = []
        for i, stage in enumerate(self.stages[:-1]):
            for j in range(self.depth):
                x = self.residual(f"DownBlock_{i}.ResidualBlock_{j}", x, *stage)
                skips.append(x)
            x = F.max_pool2d(x, 2)
        for j in range(self.depth):
            x = self.residual(f"ResidualBlock_{j}", x, *self.stages[-1])
        for i, stage in enumerate(reversed(self.stages[:-1])):
            x = F.interpolate(
                x.float(), scale_factor=2, mode="bilinear", align_corners=False
            ).bfloat16()
            for j in range(self.depth):
                x = torch.cat((x, skips.pop()), dim=1)
                x = self.residual(f"UpBlock_{i}.ResidualBlock_{j}", x, *stage)
        return self.conv("Conv_0", x).permute(0, 2, 3, 1).contiguous()
