"""Generate AIdeaLab-VideoJP clips on MLU590."""

from functools import lru_cache
from types import MethodType

import torch
from torch.nn import functional as F

from tianyi.models.aidealab_videojp.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def initial_noise(shape, *, device, dtype):
    latents = torch.randn(shape, device=device, dtype=dtype)
    values, _ = normal_noise(torch.mlu.initial_seed(), latents.numel())
    return torch.from_numpy(values).reshape_as(latents).to(device)


def project_patches(self, x):
    patches = self._conv_forward(x, self.weight, None)
    return patches + self.bias[None, :, None, None]


def down_projection(self, x):
    # The A100 kernel rounds its partial sum to BF16 between K slices.
    result = None
    for start in range(0, self.in_features, 2432):
        span = slice(start, start + 2432)
        part = F.linear(x[..., span].float(), self.weight[:, span].float())
        if result is not None:
            part = part + result.float()
        result = part.to(x.dtype)
    return result


def prepare(encoder, transformer):
    for layer in encoder.model.layers:
        proj = layer.mlp.down_proj
        proj.forward = MethodType(down_projection, proj)

    embed = transformer.patch_embed
    embed.proj.forward = MethodType(project_patches, embed.proj)
    positions = embed._get_positional_embeddings

    @lru_cache(maxsize=1)
    def position_grid(sample_height, sample_width, sample_frames, device=None):
        grid = positions(sample_height, sample_width, sample_frames, device="cpu")
        return grid.bfloat16().to(device)

    embed._get_positional_embeddings = position_grid


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", prepare=prepare, draw=initial_noise)
