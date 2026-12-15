"""Generate images with the InstantX SD3.5 IP-Adapter on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import pipeline_stable_diffusion_3_ipa as ipa
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.instantx_sd35_large_ip_adapter import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise


def attention(query, key, value, attn_mask=None, *args, **kwargs):
    if query.dtype != torch.bfloat16:
        return scaled_dot_product_attention(
            query, key, value, attn_mask, *args, **kwargs
        )
    if attn_mask is not None and attn_mask.dtype == torch.bfloat16:
        attn_mask = attn_mask.float()
    with torch.autocast("cuda", enabled=False):
        output = scaled_dot_product_attention(
            query.float(), key.float(), value.float(), attn_mask, *args, **kwargs
        )
    return output.bfloat16()


def patch_embedding(conv, pixels):
    # Match SigLIP's channel-first accumulation and round before adding the bias.
    tiles = F.unfold(pixels.cpu().float(), conv.kernel_size, stride=conv.stride)
    weights = conv.weight.cpu().float().flatten(1)
    output = weights.new_zeros((len(pixels), conv.out_channels, tiles.size(-1)))
    for i in range(weights.size(1)):
        output.addcmul_(weights[None, :, i, None], tiles[:, None, i, :])
    output = output.bfloat16() + conv.bias.cpu()[None, :, None]
    height = pixels.size(2) // conv.stride[0]
    return output.view(len(pixels), conv.out_channels, height, -1).to(pixels.device)


def load_pipeline(config):
    pipe, reference = infer.load_pipeline(config)
    conv = pipe.image_encoder.vision_model.embeddings.patch_embedding
    conv.forward = partial(patch_embedding, conv)
    return pipe, reference


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with (
        patch.object(ipa, "randn_tensor", initial_noise),
        patch.object(F, "scaled_dot_product_attention", attention),
    ):
        run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=infer.generate,
        )
