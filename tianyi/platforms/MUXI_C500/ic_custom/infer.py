"""Customize a reference image from a text instruction with IC-Custom on C500."""

from pathlib import Path

import torch
from einops import rearrange
from ic_custom.modules.autoencoder import AttnBlock
from torch.nn import functional as F

from tianyi.models.ic_custom import infer
from tianyi.models.image_to_image import run_cli

untiled_attention = AttnBlock.attention


def tiled_attention(self, x):
    height, width = x.shape[-2:]
    if height * width < 65536:
        return untiled_attention(self, x)

    x = self.norm(x)
    q, k, v = (
        rearrange(layer(x), "b c h w -> b 1 (h w) c").contiguous()
        for layer in (self.q, self.k, self.v)
    )
    # Keep all keys and values visible while limiting the query workspace.
    output = torch.empty_like(q)
    for start in range(0, q.shape[2], 128):
        tile = slice(start, start + 128)
        output[:, :, tile] = F.scaled_dot_product_attention(q[:, :, tile], k, v)
    return rearrange(output, "b 1 (h w) c -> b c h w", h=height, w=width)


if __name__ == "__main__":
    AttnBlock.attention = tiled_attention
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
