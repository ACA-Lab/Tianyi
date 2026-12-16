"""Generate 384p clips with Pyramid-Flow SD3 on MLU590."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers.utils.torch_utils import randn_tensor
from pyramid_dit import pyramid_dit_for_video_gen_pipeline as pipeline
from pyramid_dit.mmdit_modules import modeling_mmdit_block
from torch.nn import functional as F

from tianyi.models.pyramid_video import ProjectedPyramidFlow, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/pyramid_flow_sd3/config.json"


def initial_noise(shape, *, generator, device, dtype):
    # Advance the MLU generator before replacing its first draw.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(torch.mlu.initial_seed(), native.numel())
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def project(layer, width, x):
    # Round each partial product before accumulating it in FP32.
    with torch.autocast("mlu", enabled=False):
        inputs = x.bfloat16().split(width, dim=-1)
        weights = layer.weight.bfloat16().split(width, dim=1)
        total = sum(
            F.linear(a.float(), b.float()).bfloat16().float()
            for a, b in zip(inputs, weights)
        )
        output = total.bfloat16()
        if layer.bias is not None:
            output = output + layer.bias.bfloat16()
        return output


def patch_embedding(layer, x):
    patches = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return patches + layer.bias.to(patches.dtype).view(1, -1, 1, 1)


def rms_norm(layer, hidden_states):
    with torch.autocast("mlu", enabled=False):
        x = hidden_states.float()
        scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return layer.weight * (x * scale).bfloat16()


def attention(query, key, value, *, attn_mask, dropout_p, is_causal):
    if dropout_p or is_causal:
        raise ValueError(
            "Pyramid-Flow inference requires noncausal attention without dropout"
        )
    # Update the running softmax in key order, using 64 keys per tile.
    with torch.autocast("mlu", enabled=False):
        q = query.float()
        maximum = torch.full_like(q[..., :1], -torch.inf)
        denominator = torch.zeros_like(maximum)
        numerator = torch.zeros_like(q)
        for k, v, keep in zip(
            key.split(64, 2), value.split(64, 2), attn_mask.split(64, -1)
        ):
            scores = (q @ k.float().transpose(-1, -2)) * 0.125
            scores.masked_fill_(~keep, -torch.inf)
            top = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            # A query can have no visible keys in the first few tiles.
            shift = torch.where(top.isfinite(), top, 0.0)
            rescale = (maximum - shift).exp()
            weights = scores.sub_(shift).exp_()
            denominator = denominator * rescale + weights.sum(-1, keepdim=True)
            numerator = numerator * rescale + weights.bfloat16().float() @ v.float()
            maximum = top
        return (numerator / denominator).bfloat16()


class PyramidFlow(ProjectedPyramidFlow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        patch = self.dit.pos_embed.proj
        patch.forward = partial(patch_embedding, patch)
        time = self.dit.time_text_embed.timestep_embedder.linear_1
        time.forward = partial(project, time, 64)

        encoder = self.text_encoder.text_encoder_3.encoder
        for block in encoder.block:
            attn = block.layer[0].SelfAttention
            for layer in (attn.q, attn.k, attn.v, attn.o):
                layer.forward = partial(project, layer, 1408)
            output = block.layer[1].DenseReluDense.wo
            output.forward = partial(project, output, 3456)
            for part in block.layer:
                norm = part.layer_norm
                norm.forward = partial(rms_norm, norm)
        norm = encoder.final_layer_norm
        norm.forward = partial(rms_norm, norm)


if __name__ == "__main__":
    set_precision()
    pipeline.randn_tensor = initial_noise
    modeling_mmdit_block.F = SimpleNamespace(
        pad=F.pad, scaled_dot_product_attention=attention
    )
    run_cli(CONFIG, PyramidFlow, device="mlu", prefix_seed=0)
