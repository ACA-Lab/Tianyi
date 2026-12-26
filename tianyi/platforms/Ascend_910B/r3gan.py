"""Load the R3GAN EMA generator with PyTorch operators on Ascend."""

import hashlib
import pickle
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tianyi.models.r3gan import main as run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


class BiasedActivation(nn.Module):
    def forward(self, x):
        bias = self.Bias.to(x.dtype).float().view(1, -1, 1, 1)
        return F.leaky_relu(x.float() + bias, 0.2).to(x.dtype)


class InterpolativeUpsampler(nn.Module):
    def forward(self, x):
        size = self.Kernel.shape[-1]
        result = F.conv_transpose2d(
            x.float().flatten(0, 1).unsqueeze(1),
            4 * self.Kernel.view(1, 1, size, size),
            stride=2,
            padding=(size - 2) // 2,
        )
        return result.reshape(*x.shape[:2], *result.shape[-2:]).to(x.dtype)


class Convolution(nn.Module):
    def forward(self, x):
        return F.conv2d(
            x,
            self.Layer.weight.to(x.dtype),
            padding=self.Layer.padding,
            groups=self.Layer.groups,
        )


class ResidualBlock(nn.Module):
    def forward(self, x):
        y = self.LinearLayer1(x)
        y = self.LinearLayer2(self.NonLinearity1(y))
        return x + self.LinearLayer3(self.NonLinearity2(y))


class UpsampleLayer(nn.Module):
    def forward(self, x):
        if hasattr(self, "LinearLayer"):
            x = self.LinearLayer(x)
        return self.Resampler(x)


class GenerativeBasis(nn.Module):
    def forward(self, x):
        weights = self.LinearLayer(x).view(x.shape[0], -1, 1, 1)
        return self.Basis.view(1, -1, 4, 4) * weights


class GeneratorStage(nn.Module):
    def forward(self, x):
        x = x.to(self.DataType)
        for layer in self.Layers:
            x = layer(x)
        return x


class Generator(nn.Module):
    def forward(self, x, label):
        if hasattr(self, "EmbeddingLayer"):
            x = torch.cat([x, self.EmbeddingLayer(label)], dim=1)
        for stage in self.MainLayers:
            x = stage(x)
        return self.AggregationLayer(x)


class Wrapper(nn.Module):
    def forward(self, x, label):
        return self.Model(x, label)


class GeneratorLoader(pickle.Unpickler):
    # Match names stored by the upstream CUDA training code.
    layers = {
        "BiasedActivation": BiasedActivation,
        "InterpolativeUpsampler": InterpolativeUpsampler,
        "Convolution": Convolution,
        "ResidualBlock": ResidualBlock,
        "UpsampleLayer": UpsampleLayer,
        "GenerativeBasis": GenerativeBasis,
        "GeneratorStage": GeneratorStage,
        "Generator": Generator,
    }

    def find_class(self, module, name):
        if module in ("training.networks_baseline", "training.networks"):
            return Wrapper
        if module.startswith(("BaselineGAN.", "R3GAN.")):
            if "Discrimin" in name or "Downsample" in name:
                return nn.Module
            return self.layers[name.removesuffix("CUDA")]
        if (module, name) == ("dnnlib.util", "EasyDict"):
            return dict
        return super().find_class(module, name)


class CifarActivation(nn.Module):
    def forward(self, x):
        y = x + self.Bias.to(x.dtype).view(1, -1, 1, 1)
        return F.leaky_relu(y.float(), 0.2).to(x.dtype)


class CifarConvolution(nn.Module):
    def forward(self, x):
        def operand(tensor):
            if x.dtype == torch.float32:
                # The CIFAR-10 reference rounds FP32 operands to a 10-bit mantissa.
                bits = tensor.contiguous().view(torch.int32)
                return ((bits + 4096) & -8192).view(torch.float32)
            return tensor.to(x.dtype).float()

        return F.conv2d(
            operand(x),
            operand(self.Layer.weight),
            padding=self.Layer.padding,
            groups=self.Layer.groups,
        ).to(x.dtype)


class CifarLoader(GeneratorLoader):
    layers = {
        **GeneratorLoader.layers,
        "BiasedActivation": CifarActivation,
        "Convolution": CifarConvolution,
    }


def load_generator(stream, *, sha256, loader=GeneratorLoader):
    # Check the complete pickle against the pinned Hugging Face revision before loading.
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError("Unexpected R3GAN checkpoint digest")
    stream.seek(0)
    return loader(stream).load()["G_ema"]


def main(name, sha256, loader=GeneratorLoader):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        config,
        device="npu:0",
        latent_dtype=np.float32,
        output_device="cpu",
        loader=partial(load_generator, sha256=sha256, loader=loader),
    )
