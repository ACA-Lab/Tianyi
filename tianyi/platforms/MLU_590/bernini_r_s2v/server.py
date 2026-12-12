"""Run the two Bernini denoisers with native MLU attention and host offload."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.bernini_r_s2v.offload import enable_pinned_copies
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.server import enable_mlu_streams

# Self-attention over the 81-frame clip and the conditioning tokens.
SELF_ATTENTION = (1, 40, 29728, 128)


def sequence_major(tensor):
    if tensor.stride(-1) == 1:
        return tensor
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def enable_attention(ops):
    sdpa = ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        if (
            not args
            and kwargs == {"attn_mask": None, "dropout_p": 0.0, "is_causal": False}
            and query.device.type == "mlu"
            and query.shape == key.shape == value.shape == SELF_ATTENTION
            and query.dtype == key.dtype == value.dtype == torch.float16
            and value.stride(-1) == 1
            and (query.stride(-1) != 1 or key.stride(-1) != 1)
        ):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return sdpa(sequence_major(query), sequence_major(key), value, **kwargs)
        return sdpa(query, key, value, *args, **kwargs)

    ops.scaled_dot_product_attention = attention


def prepare():
    import comfy_kitchen

    for backend in ("cuda", "triton"):
        comfy_kitchen.registry.disable(backend)

    import comfy.model_management as management
    import comfy.ops

    enable_mlu_streams(management)
    management.synchronize = torch.mlu.synchronize
    enable_pinned_copies(management)
    enable_attention(comfy.ops)


if __name__ == "__main__":
    run(prepare)
