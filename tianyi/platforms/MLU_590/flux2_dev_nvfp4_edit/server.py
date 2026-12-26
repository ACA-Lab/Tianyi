"""Split large attention queries to limit peak memory on high-resolution images."""

from functools import wraps

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def tiled_attention(attention):
    @wraps(attention)
    def call(query, key, value, *args, **kwargs):
        import torch

        if query.device.type != "mlu" or query.shape[-2] * key.shape[-2] <= 100_000_000:
            return attention(query, key, value, *args, **kwargs)
        if args or kwargs.get("is_causal") or kwargs.get("dropout_p", 0):
            raise ValueError("Tiled attention requires noncausal SDPA without dropout")

        mask = kwargs.pop("attn_mask", None)
        outputs = []
        for start in range(0, query.shape[-2], 256):
            end = start + 256
            chunk_mask = mask
            if (
                mask is not None
                and mask.ndim >= 2
                and mask.shape[-2] == query.shape[-2]
            ):
                chunk_mask = mask[..., start:end, :]
            outputs.append(
                attention(
                    query[..., start:end, :], key, value, attn_mask=chunk_mask, **kwargs
                )
            )
        return torch.cat(outputs, dim=-2)

    return call


def prepare():
    import comfy.ops

    comfy.ops.scaled_dot_product_attention = tiled_attention(
        comfy.ops.scaled_dot_product_attention
    )


if __name__ == "__main__":
    run(prepare)
