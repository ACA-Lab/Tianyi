"""VINCIE input sampling, CPU VAE encoding and first-block attention on C500."""

import math
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from .attention import joint_attention, project, rotary, single_attention, video_norm


def noise(seed, shape, *, dtype=torch.float32, **kwargs):
    values = normal(seed, math.prod(shape))
    return torch.from_numpy(values).reshape(shape).to(dtype)


def encode(generator, image):
    import generate
    from diffusers.models.autoencoders import vae

    conv3d = F.conv3d

    def convolve(x, weight, bias=None, *args, **kwargs):
        if x.dtype != torch.bfloat16:
            return conv3d(x, weight, bias, *args, **kwargs)
        bias = bias.float() if bias is not None else None
        return conv3d(x.float(), weight.float(), bias, *args, **kwargs).bfloat16()

    device = next(generator.vae.parameters()).device
    seed = int(generator.config.generation.seed)
    # The posterior and diffusion noise both start at the fixture seed.
    with (
        torch.random.fork_rng(devices=[device]),
        patch.object(generate, "get_device", return_value=torch.device("cpu")),
        patch.object(F, "conv3d", convolve),
        patch.object(vae, "randn_tensor", partial(noise, seed)),
        torch.autocast("cpu", enabled=False),
    ):
        torch.cuda.manual_seed(seed)
        generator.vae.cpu()
        try:
            return generator.vae_encode([image.cpu()])[0].to(device)
        finally:
            generator.vae.to(device)


def configure(dit):
    from models.dit import attention

    attention.flash_attn_varlen_func = single_attention
    first = dit.blocks[0].attn
    project(dit.vid_in.proj, left_pad=4)
    project(dit.txt_in, text=True)
    project(first.proj_qkv.vid)
    project(first.proj_qkv.txt, text=True)
    project(first.proj_out.vid)
    for norm in (first.norm_q.vid, first.norm_k.vid):
        norm.forward = partial(video_norm, norm)
    first.rope.register_forward_hook(rotary)
    first.attn.forward = joint_attention
