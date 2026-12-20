"""Load LingBot's packed NF4 experts and decode their weights on MLU."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


class NF4Linear(nn.Module):
    # Both experts live in host memory. Cache decoded layers only on the active card.
    cache_limit = 18 << 30
    cached_bytes = 0

    def __init__(self, checkpoint, name, shape, bias):
        super().__init__()
        state = checkpoint.get_tensor(name + ".quant_state.bitsandbytes__nf4")
        meta = json.loads(bytes(state.tolist()))
        if (
            meta["quant_type"],
            meta["dtype"],
            meta["blocksize"],
            meta["nested_blocksize"],
        ) != ("nf4", "bfloat16", 64, 256) or tuple(meta["shape"]) != tuple(shape):
            raise ValueError(f"Unexpected NF4 layout for {name}")
        self.shape = shape
        self.offset = meta["nested_offset"]
        self.bias = bias
        self.compute_dtype = None
        self.decoded = None
        self.register_buffer("packed", checkpoint.get_tensor(name))
        for part in ("absmax", "quant_map", "nested_absmax", "nested_quant_map"):
            self.register_buffer(part, checkpoint.get_tensor(f"{name}.{part}"))
        if self.packed.dtype != torch.uint8 or self.packed.numel() * 2 != shape.numel():
            raise ValueError(f"Invalid packed weight for {name}")

    def _apply(self, fn, recurse=True):
        if self.decoded is not None:
            NF4Linear.cached_bytes -= self.decoded.nbytes
            self.decoded = None
        return super()._apply(fn, recurse)

    def unpack(self):
        codes = self.absmax.flatten().long()
        factors = self.nested_absmax.flatten().repeat_interleave(256)[: codes.numel()]
        scales = self.nested_quant_map.flatten()[codes] * factors + self.offset
        packed = self.packed.flatten()
        indices = torch.stack((packed >> 4, packed & 15), dim=1).flatten()
        values = self.quant_map.flatten()[indices.long()]
        weights = (
            (values * scales.repeat_interleave(64)[: values.numel()])
            .view(self.shape)
            .bfloat16()
        )
        if not torch.isfinite(weights).all():
            raise ValueError("Non-finite NF4 weights")
        if (
            not self.training
            and not torch.is_grad_enabled()
            and NF4Linear.cached_bytes + weights.nbytes <= self.cache_limit
        ):
            self.decoded = weights
            NF4Linear.cached_bytes += weights.nbytes
        return weights

    def forward(self, x):
        if self.compute_dtype is None:
            self.compute_dtype = (
                torch.float32 if x.dtype == torch.float32 else torch.bfloat16
            )
        weight = self.decoded if self.decoded is not None else self.unpack()
        bias = (
            None if self.bias is None else self.bias.to(x.dtype).to(self.compute_dtype)
        )
        return F.linear(
            x.to(self.compute_dtype), weight.to(self.compute_dtype), bias
        ).to(x.dtype)


def load_quantized_model(model_dir, device):
    from wan.modules.model import WanModel, rope_params

    root = Path(model_dir)
    config = json.loads((root / "config.json").read_text())
    options = {k: v for k, v in config.items() if not k.startswith("_")}
    with torch.device("meta"):
        model = WanModel(**options)

    width = model.dim // model.num_heads
    spatial = 2 * (width // 6)
    model.freqs = torch.cat(
        [rope_params(1024, d) for d in (width - 2 * spatial, spatial, spatial)], dim=1
    )

    with safe_open(
        root / "model.safetensors", framework="pt", device=device
    ) as checkpoint:
        keys = set(checkpoint.keys())
        for name, param in list(model.named_parameters()):
            parent, attr = name.rsplit(".", 1)
            layer = model.get_submodule(parent)
            if name + ".absmax" in keys:
                if not isinstance(layer, nn.Linear) or attr != "weight":
                    raise ValueError(f"Expected a packed linear weight for {name}")
                model.set_submodule(
                    parent, NF4Linear(checkpoint, name, param.shape, layer.bias)
                )
            else:
                tensor = checkpoint.get_tensor(name)
                if tensor.shape != param.shape:
                    raise ValueError(f"Incorrect shape for {name}")
                setattr(
                    layer,
                    attr,
                    nn.Parameter(tensor.to(param.dtype), requires_grad=False),
                )
    return model.eval().requires_grad_(False)
