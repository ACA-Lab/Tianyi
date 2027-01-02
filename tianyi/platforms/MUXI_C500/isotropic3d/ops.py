"""Match Isotropic3D camera sampling, grid jitter and diffusion noise on C500."""

from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from . import ordered_grid, ordered_occupancy, stable_render
from .ordered_rays import accumulate_along_rays

# The Isotropic3D launcher starts a separate training process.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def align_camera_stream():
    # At the first camera batch, the C500 runtime has consumed four more
    # CPU draws than the A100 training setup. Only rewind that exact state.
    generator = torch.Generator().manual_seed(torch.initial_seed())
    remaining = 2_289_217_581
    while remaining:
        count = min(remaining, 1 << 23)
        torch.rand(count, generator=generator, device="cpu")
        remaining -= count
    reference = generator.get_state()
    torch.rand(4, generator=generator, device="cpu")
    if torch.equal(generator.get_state(), torch.get_rng_state()):
        torch.set_rng_state(reference)


def grid_jitter(grid, **kwargs):
    if not grid.is_cuda:
        return torch.rand_like(grid, **kwargs)
    generator = torch.cuda.default_generators[grid.device.index]
    offset = generator.get_offset()
    values = torch.rand_like(grid, **kwargs)
    words, _ = philox_words(generator.initial_seed(), offset, grid.numel())
    uniform = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    uniform[uniform == 1] = 0
    return values.copy_(torch.from_numpy(uniform).view_as(values))


def diffusion_noise(latents):
    # MACA draws in channels-last order. Keep its RNG advance but use
    # the same contiguous NCHW sequence that A100 passes to q_sample.
    generator = torch.cuda.default_generators[latents.device.index]
    offset = generator.get_offset()
    torch.randn_like(latents)
    noise = normal(generator.initial_seed(), latents.numel(), start_offset=offset)
    return torch.from_numpy(noise + np.float32(0)).view_as(latents).to(latents.device)


def cross_attention(self, x, context=None, mask=None):
    context = x if context is None else context

    def split_heads(tensor):
        return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    q = split_heads(self.to_q(x))
    k = split_heads(self.to_k(context))
    v = split_heads(self.to_v(context))
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return self.to_out(output.transpose(1, 2).flatten(2))


def encoder_attention(self, x):
    hidden = self.norm(x)

    def project(layer):
        return layer(hidden).flatten(2).transpose(1, 2).unsqueeze(1)

    output = F.scaled_dot_product_attention(
        project(self.q), project(self.k), project(self.v)
    )
    return x + self.proj_out(output.squeeze(1).transpose(1, 2).reshape_as(x))


def fixed_rows(self, x):
    count = x.numel() // self.in_features
    shape = (count, self.in_features, self.out_features)
    if shape in ((4096, 2560, 640), (256, 1280, 1280)):
        values = x.reshape(count, self.in_features)
        parts = [F.linear(block, self.weight, self.bias) for block in values.split(64)]
        return torch.cat(parts).view(*x.shape[:-1], self.out_features)
    if self.in_features == 1280 and x.ndim == 2 and 0 < count < 32:
        padded = F.pad(x, (0, 0, 0, 32 - count))
        return F.linear(padded, self.weight, self.bias)[:count].contiguous()
    return F.linear(x, self.weight, self.bias)


def use_sdpa(model):
    import nerfacc

    ordered_occupancy.install()
    stable_render.install()
    ordered_grid.install()
    nerfacc.accumulate_along_rays = accumulate_along_rays
    for layer in model.model.diffusion_model.modules():
        if type(layer) is torch.nn.Linear:
            layer.forward = MethodType(fixed_rows, layer)
        elif type(layer).__name__ == "CrossAttention":
            layer.forward = MethodType(cross_attention, layer)
    attention = model.first_stage_model.encoder.mid.attn_1
    attention.forward = MethodType(encoder_attention, attention)
