"""Run Matrix-Game with single-card FlashAttention on MetaX C500."""

import parallel_infer
import torch
from flash_attn import flash_attn_func

from tianyi.models.matrix_game.infer import main


def local_attention(
    _group,
    q,
    k,
    v,
    dropout_p,
    causal,
    joint_tensor_query=None,
    joint_tensor_key=None,
    joint_tensor_value=None,
    joint_strategy=None,
):
    # Matrix-Game appends the unpadded text tokens after the video tokens.
    if joint_tensor_query is not None:
        q = torch.cat((q, joint_tensor_query), dim=1)
        k = torch.cat((k, joint_tensor_key), dim=1)
        v = torch.cat((v, joint_tensor_value), dim=1)
    return flash_attn_func(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        dropout_p=dropout_p,
        causal=causal,
    )


def use_local_attention(pipeline):
    transformer = pipeline.transformer
    for block in transformer.double_blocks + transformer.single_blocks:
        block.hybrid_seq_parallel_attn = local_attention


if __name__ == "__main__":
    parallel_infer.parallelize_transformer = use_local_attention
    main()
