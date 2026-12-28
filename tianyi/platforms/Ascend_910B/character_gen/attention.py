import torch


def attend(query, key, value, mask, heads):
    if mask is not None:
        raise ValueError("CharacterGen multi-view attention expects unmasked inputs")
    batch_heads, tokens, width = query.shape
    scale = width**-0.5
    if query.dtype == torch.float32:
        # The last reference block uses identity projections. Keep its scores in FP32.
        with torch.autocast(query.device.type, enabled=False):
            keys = key.transpose(-1, -2)
            return torch.cat(
                [
                    (part.bmm(keys) * scale).softmax(-1).bmm(value)
                    for part in query.split(384, dim=1)
                ],
                dim=1,
            )

    import torch_npu

    tensors = [
        x.reshape(batch_heads // heads, heads, -1, width).contiguous()
        for x in (query, key, value)
    ]
    output = torch_npu.npu_fusion_attention(
        *tensors, heads, "BNSD", scale=scale, keep_prob=1.0
    )[0]
    return output.reshape(batch_heads, tokens, width)
