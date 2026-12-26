"""Generate a position-free IC-Custom edit on MLU590."""

import math
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

sdpa = F.scaled_dot_product_attention


def attention(q, k, v, *args, **kwargs):
    if args or kwargs or q.device.type != "mlu" or q.ndim != 4:
        return sdpa(q, k, v, *args, **kwargs)

    # The decoder runs on CPU. Only the encoder and transformer can exceed
    # 16 GiB of attention scores on the card.
    score_bytes = math.prod(q.shape[:3]) * k.shape[-2] * 4
    if score_bytes < 16 * 1024**3 or q.shape[1] not in (1, 24):
        return sdpa(q, k, v)
    if q.shape[1] == 24 and q.shape[-2] >= 65536:
        return sdpa(q.contiguous(), k.contiguous(), v.contiguous())

    output = torch.empty_like(q)
    for start in range(0, q.shape[-2], 512):
        rows = slice(start, start + 512)
        output[..., rows, :] = sdpa(q[..., rows, :], k, v)
    return output


def t5_norm(self, hidden_states):
    # Round before applying the BF16 scale, as in Transformers' T5LayerNorm.
    variance = hidden_states.float().square().mean(-1, keepdim=True)
    normalized = hidden_states * torch.rsqrt(variance + self.eps)
    return self.weight * normalized.to(self.weight.dtype)


def initial_noise(num_samples, height, width, device, dtype, seed):
    shape = (16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    samples = []
    for i in range(num_samples):
        values, _ = normal_noise(seed + i, math.prod(shape), positive_radius=True)
        values += 0.0  # Match torch.randn's positive zero before the BF16 cast.
        samples.append(torch.from_numpy(values).view(shape))
    return torch.stack(samples).to(dtype).to(device)


def install_vae_noise(regularizer, seed):
    # Both VAE encodes draw from one stream across the entire request list.
    forward = regularizer.forward
    offset = 0

    def draw(mean):
        nonlocal offset
        values, offset = normal_noise(seed, mean.numel(), offset, positive_radius=True)
        return torch.from_numpy(values).view_as(mean).to(mean)

    def sample(z):
        with patch.object(torch, "randn_like", draw):
            return forward(z)

    regularizer.forward = sample


def load_pipeline(config):
    from tianyi.models.ic_custom.infer import load_pipeline as load

    pipe = load(config, device="mlu:0")
    install_vae_noise(pipe.ae.reg, config["vae_seed"])
    embed = pipe.model.pe_embedder.forward
    pipe.model.pe_embedder.forward = lambda ids: embed(ids.cpu()).to(ids.device)
    for layer in pipe.t5.hf_module.encoder.modules():
        if type(layer).__name__ == "FusedRMSNorm":
            layer.forward = MethodType(t5_norm, layer)
    return pipe


def main():
    prepare_runtime()
    from ic_custom.pipelines import ic_custom_pipeline

    from tianyi.models.ic_custom import infer
    from tianyi.models.image_to_image import run_cli

    config = Path(infer.__file__).with_name("config.json")
    with (
        patch.object(ic_custom_pipeline, "get_noise", initial_noise),
        patch.object(F, "scaled_dot_product_attention", attention),
    ):
        run_cli(load_pipeline, infer.edit, config, __doc__)


if __name__ == "__main__":
    main()
