"""Window attention on packed TripoSF voxels."""

import torch.nn.functional as F


def flash_attn_qkvpacked_func(qkv):
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_len):
    import torch_npu

    ends = cu_seqlens.cpu().tolist()
    if ends[0] or ends[-1] != len(qkv) or max_len > 512:
        raise ValueError("Invalid TripoSF window boundaries")
    result = qkv.new_empty(len(qkv), *qkv.shape[2:])
    for start in range(0, len(ends) - 1, 512):
        group = ends[start : start + 513]
        left, right = group[0], group[-1]
        lengths = [end - left for end in group[1:]]
        q, k, v = (t.contiguous() for t in qkv[left:right].unbind(1))
        result[left:right] = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            q.shape[1],
            "TND",
            scale=q.shape[-1] ** -0.5,
            keep_prob=1.0,
            actual_seq_qlen=lengths,
            actual_seq_kvlen=lengths,
        )[0]
    return result
