"""Bound the memory of joint attention in the 97-frame FastHunyuan workflow."""

from comfy.ldm.modules.attention import attention_pytorch, wrap_attn


@wrap_attn
def joint_attention(query, key, value, heads, mask=None, **kwargs):
    if query.device.type != "mlu" or query.shape[-2] < 51_000:
        return attention_pytorch(query, key, value, heads, mask=mask, **kwargs)

    batch, _, tokens, channels = query.shape
    if mask is not None and (mask.ndim < 2 or mask.shape[-2] not in (1, tokens)):
        raise ValueError("Unexpected FastHunyuan attention mask shape")
    if kwargs.get("skip_output_reshape", False):
        output = query.new_empty((batch, heads, tokens, channels))
    else:
        output = query.new_empty((batch, tokens, heads * channels))
    for start in range(0, tokens, 256):
        end = min(start + 256, tokens)
        block_mask = mask
        if mask is not None and mask.shape[-2] == tokens:
            block_mask = mask[..., start:end, :]
        output[..., start:end, :] = attention_pytorch(
            query[..., start:end, :], key, value, heads, mask=block_mask, **kwargs
        )
    return output
