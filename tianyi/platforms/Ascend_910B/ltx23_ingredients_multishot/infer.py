from unittest.mock import patch

from tianyi.models.ltx23_ingredients_multishot.infer import pad_reference
from tianyi.platforms.Ascend_910B.attention import attention
from tianyi.platforms.Ascend_910B.comfy_ltx import main


def denoising_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if dropout_p or is_causal or enable_gqa:
        raise ValueError(
            "Ingredients expects non-causal attention without dropout or GQA"
        )
    batch, heads, length, _ = query.shape
    # Limit each FP32 attention score matrix to 128M elements.
    step = max(32, min(length, 128 * 1024 * 1024 // (batch * heads * key.size(-2))))
    key, value = key.float(), value.float()
    result = query.new_empty((batch, heads, length, value.size(-1)))
    for start in range(0, length, step):
        rows = slice(start, start + step)
        mask = attn_mask
        if mask is not None and mask.ndim >= 2 and mask.size(-2) != 1:
            mask = mask[..., rows, :]
        result[:, :, rows] = attention(query[:, :, rows], key, value, mask, scale)
    return result


def sample(**inputs):
    import comfy.ops
    from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced

    with patch.object(comfy.ops, "scaled_dot_product_attention", denoising_attention):
        return SamplerCustomAdvanced.execute(**inputs)


if __name__ == "__main__":
    main(
        "ltx23_ingredients_multishot",
        image_node="24",
        prepare_image=pad_reference,
        handlers={"SamplerCustomAdvanced": sample},
        native_noise=True,
    )
