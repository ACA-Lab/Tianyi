"""Split long video queries and reproduce the ER-SDE noise draws."""

import sys
from math import ceil

import torch

from tianyi.platforms.MLU_590.comfy_krea import install_mlu_logit
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def draw_noise(seed, count, offset):
    # An A100 draw consumes four Philox words per thread in each pass.
    passes = ceil(count / (4 * 108 * 2048))
    return normal_noise(seed, offset // 4, count), offset + 4 * passes


def prepare():
    from comfy import ops

    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    original = ops.scaled_dot_product_attention

    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if (
            q.device.type == "mlu"
            and q.dtype == k.dtype == v.dtype == torch.float16
            and q.ndim == 4
            and q.shape == k.shape == v.shape
            and q.shape[:2] == (1, 16)
            and q.shape[-1] == 128
            and q.shape[-2] >= 49600
            and attn_mask is None
            and not dropout_p
            and not is_causal
            and not kwargs
        ):
            # All queries see the full text and video sequence.
            parts = [
                original(part, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
                for part in q.split(256, dim=-2)
            ]
            return torch.cat(parts, dim=-2)
        return original(q, k, v, attn_mask, dropout_p, is_causal, **kwargs)

    ops.scaled_dot_product_attention = attention
    install_mlu_logit()
    install_sampler(draw_noise, name="sample_er_sde")


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    run(prepare, convolution_tf32=False)
