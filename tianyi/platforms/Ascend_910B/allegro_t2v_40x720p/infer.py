"""Run the Allegro transformer and tiled VAE on one Ascend 910B."""

from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu
from diffusers.models.attention_processor import AllegroAttnProcessor2_0

from tianyi.models.allegro_t2v_40x720p import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def flash_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False):
    def fused(q, k, v):
        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            q.shape[1],
            "BNSD",
            scale=q.shape[-1] ** -0.5,
            keep_prob=1.0,
        )[0]

    if attn_mask is None:
        return fused(query, key, value)

    # T5 pads on the right. The additive mask repeats the same row for every head.
    lengths = (attn_mask[:, 0, 0].cpu() == 0).sum(-1).tolist()
    return torch.cat(
        [
            fused(query[i : i + 1], key[i : i + 1, :, :n], value[i : i + 1, :, :n])
            for i, n in enumerate(lengths)
        ]
    )


class AllegroAttention(AllegroAttnProcessor2_0):
    @wraps(AllegroAttnProcessor2_0.__call__)
    def __call__(self, *args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", flash_attention):
            return super().__call__(*args, **kwargs)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for block in pipe.transformer.transformer_blocks:
        block.attn1.set_processor(AllegroAttention())
        block.attn2.set_processor(AllegroAttention())
    return pipe


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with cpu_generator():
        run_cli(load_pipeline, config, device="npu:0", placement_override="resident")
