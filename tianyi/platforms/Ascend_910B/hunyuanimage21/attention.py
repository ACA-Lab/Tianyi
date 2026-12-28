import torch_npu


def flash_attn_no_pad(
    qkv, key_padding_mask, causal=False, dropout_p=0.0, softmax_scale=None
):
    if causal or dropout_p:
        raise ValueError(
            "HunyuanImage inference uses non-causal attention without dropout"
        )

    batch, length, _, heads, width = qkv.shape
    valid = key_padding_mask.bool().cpu()
    ends = tuple(valid.sum(1).cumsum(0).tolist())
    indices = valid.flatten().nonzero().flatten().to(qkv.device)
    packed = qkv.flatten(0, 1).index_select(0, indices)
    q, k, v = (t.contiguous() for t in packed.unbind(1))
    output = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        head_num=heads,
        input_layout="TND",
        scale=width**-0.5 if softmax_scale is None else softmax_scale,
        keep_prob=1.0,
        actual_seq_qlen=ends,
        actual_seq_kvlen=ends,
    )[0]
    padded = output.new_zeros((batch * length, heads, width))
    return padded.index_copy_(0, indices, output).reshape(batch, length, heads, width)
