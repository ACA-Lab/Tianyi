"""Run the 480p ToonComposer pipeline on MLU590."""

import torch
import torch.nn.functional as F
import torch_mlu  # noqa: F401
from model import dera, dit, image_encoder

from tianyi.models.tooncomposer.infer import main


def attention(
    q,
    k,
    v,
    *,
    k_lens=None,
    dropout_p=0.0,
    causal=False,
    version=None,
    window_size=(-1, -1),
    softmax_scale=None,
    q_scale=None,
    **kwargs,
):
    if dropout_p or tuple(window_size) != (-1, -1):
        raise ValueError(
            "ToonComposer inference requires global attention without dropout"
        )
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    output_dtype = q.dtype
    q, k, v = (x.to(dtype).transpose(1, 2) for x in (q, k, v))
    if q_scale is not None:
        q = q * q_scale

    def attend(query, key, value):
        return F.scaled_dot_product_attention(
            query, key, value, is_causal=causal, scale=softmax_scale
        )

    if k_lens is None:
        out = attend(q, k, v)
    else:
        # Each frame attends only to the unpadded text tokens.
        out = torch.cat(
            [
                attend(q[i : i + 1], k[i : i + 1, :, :n], v[i : i + 1, :, :n])
                for i, n in enumerate(map(int, k_lens))
            ]
        )
    return out.transpose(1, 2).contiguous().to(output_dtype)


if __name__ == "__main__":
    for module in (dit, image_encoder, dera):
        module.flash_attention = attention
    main(device="mlu")
