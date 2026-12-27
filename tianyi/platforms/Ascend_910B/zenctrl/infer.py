"""Generate a product image from ZenCtrl's two subject conditions."""

from functools import partial
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.models.embeddings import FluxPosEmbed
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.zenctrl.infer import infer, main
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import draw


def generate_image(pipeline, **request):
    # FLUX draws the initial latent first, then encodes each subject separately.
    offsets = iter((1, 2))

    def condition_noise(shape, **kwargs):
        return draw(shape, counter=next(offsets), **kwargs)

    with (
        patch.object(pipeline_flux, "randn_tensor", partial(draw, counter=0)),
        patch.object(vae, "randn_tensor", condition_noise),
    ):
        infer(pipeline, **request)


if __name__ == "__main__":
    use_fp32()
    embed = FluxPosEmbed.forward

    def positions(self, ids):
        return tuple(x.to(ids.device) for x in embed(self, ids.cpu()))

    with (
        patch.object(FluxPosEmbed, "forward", positions),
        fp32_attention(dtype=torch.bfloat16, heads=24, head_dim=128, query_chunk=1024),
    ):
        main(device="npu:0", generate_image=generate_image)
