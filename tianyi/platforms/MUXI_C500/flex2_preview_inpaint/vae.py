"""Keep Flex2's last two encoder normalizations consistent with BF16 GroupNorm."""

import gc

import nodes
import numpy as np
import torch
from comfy import model_management


def rounded_stats(values):
    return torch.from_numpy(values).float().bfloat16().float().numpy()


def normalize(layer, inputs, output):
    # The A100 kernel rounds the mean and reciprocal standard deviation before
    # applying the per-channel weights. Keep the reduction separate from that cast.
    x = inputs[0].detach().cpu().double().numpy()
    groups = x.reshape(layer.num_groups, -1)
    mean = rounded_stats(groups.mean(axis=1, keepdims=True))
    inv_std = rounded_stats(1 / np.sqrt(groups.var(axis=1, keepdims=True) + layer.eps))
    weight = layer.weight.detach().cpu().float().numpy().reshape(layer.num_groups, -1)
    bias = layer.bias.detach().cpu().float().numpy().reshape(-1, 1, 1)
    scale = (weight * inv_std).reshape(-1, 1, 1)
    result = (groups - mean).reshape(x.shape) * scale + bias
    return torch.from_numpy(result).float().bfloat16().to(output.device)


def reject_tiled_decode(*args, **kwargs):
    raise RuntimeError("Flex.2 requires enough memory for full-frame VAE decoding")


class VAELoader(nodes.VAELoader):
    def load_vae(self, vae_name):
        (vae,) = super().load_vae(vae_name)
        vae.decode_tiled_ = reject_tiled_decode
        encoder = vae.first_stage_model.encoder
        encoder.mid.block_2.norm2.register_forward_hook(normalize)
        encoder.norm_out.register_forward_hook(normalize)
        return (vae,)


class VAEDecode(nodes.VAEDecode):
    def decode(self, vae, samples):
        # Release the denoiser before decoding the entire 1024px image.
        model_management.free_memory(1e30, model_management.get_torch_device(), [])
        gc.collect()
        model_management.soft_empty_cache()
        return super().decode(vae, samples)
