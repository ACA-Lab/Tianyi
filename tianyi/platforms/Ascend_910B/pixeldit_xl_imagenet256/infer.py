"""Generate ImageNet classes with PixelDiT-XL on Ascend 910B."""

from functools import partial
from unittest.mock import patch

import torch
import torch_npu
from PIL import Image
from pixdit_core import modules

from tianyi.models.imagenet_sampling import main
from tianyi.models.pixeldit_xl_imagenet256 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def attention(query, key, value, *, attn_mask, dropout_p):
    mask = None
    if attn_mask is not None:
        # The NPU kernel marks excluded positions with True.
        mask = ~attn_mask.expand(
            query.size(0), 1, query.size(-2), key.size(-2)
        ).contiguous()
    return torch_npu.npu_fusion_attention(
        query.bfloat16().contiguous(),
        key.bfloat16().contiguous(),
        value.bfloat16().contiguous(),
        query.size(1),
        "BNSD",
        atten_mask=mask,
        scale=query.size(-1) ** -0.5,
        keep_prob=1.0 - dropout_p,
        inner_precise=0,
    )[0]


def generate(*components, label, seed):
    with torch.autocast("npu", dtype=torch.bfloat16):
        return infer.generate(*components, label=label, seed=seed, device="npu")


if __name__ == "__main__":
    use_fp32()
    with patch.object(modules, "scaled_dot_product_attention", attention):
        main(
            partial(infer.load_model, device="npu"),
            generate,
            __doc__,
            save=Image.Image.save,
        )
