"""Generate images with CogView4 6B on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
import torch_npu
from diffusers.models.transformers import transformer_cogview4

from tianyi.models.cogview4_6b import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


class CogViewOps:
    silu = staticmethod(torch.nn.functional.silu)

    @staticmethod
    def scaled_dot_product_attention(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
    ):
        if attn_mask is not None or dropout_p or is_causal:
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask, dropout_p, is_causal
            )
        return torch_npu.npu_fusion_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            query.size(1),
            "BNSD",
            scale=query.size(-1) ** -0.5,
            keep_prob=1.0,
        )[0]


if __name__ == "__main__":
    use_fp32()
    transformer_cogview4.F = CogViewOps
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
