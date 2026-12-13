"""Generate four views with the pixel-conditioned ImageDream checkpoint on MLU590."""

from xformers import ops
from xformers.ops import memory_efficient_attention

from tianyi.models.imagedream.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def attention(q, k, v, attn_bias=None, op=None):
    # ImageDream folds the batch and heads into one axis.
    output = memory_efficient_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attn_bias=attn_bias, op=op
    )
    return output.squeeze(0)


if __name__ == "__main__":
    set_precision()
    ops.memory_efficient_attention = attention
    main(device="mlu")
