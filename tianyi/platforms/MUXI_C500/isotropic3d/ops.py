"""Match Isotropic3D camera sampling, grid jitter and diffusion noise on C500."""

from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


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


def use_sdpa(model):
    for layer in model.model.diffusion_model.modules():
        if type(layer).__name__ == "CrossAttention":
            layer.forward = MethodType(cross_attention, layer)
    attention = model.first_stage_model.encoder.mid.attn_1
    attention.forward = MethodType(encoder_attention, attention)
