"""Run the QuantStack Wan workflows with full-sequence attention on MLU590."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server
from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.server import enable_mlu_streams

# Each latent frame contributes one token per 2 × 2 patch.
SELF_ATTENTION_SHAPES = {
    (1, 40, 21 * 36 * 64, 128),
    (1, 40, 21 * 45 * 80, 128),
    (2, 40, 14 * 30 * 52, 128),
    (2, 40, 15 * 44 * 80, 128),
    (2, 24, 31 * 22 * 40, 128),
}


def prepare_server(work, config):
    prepare_gguf_server(work, config)
    config["server_args"].append("--disable-dynamic-vram")


def sequence_major(tensor):
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def prepare():
    from comfy import model_management, ops

    enable_mlu_streams(model_management)
    model_management.synchronize = torch.mlu.synchronize
    install(solve_on_cpu)
    original = ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and query.device.type == "mlu"
            and query.dtype == key.dtype == value.dtype == torch.float16
            and query.shape == key.shape == value.shape
            and query.shape in SELF_ATTENTION_SHAPES
        ):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return original(
                    sequence_major(query),
                    sequence_major(key),
                    sequence_major(value),
                    *args,
                    **kwargs,
                )
        return original(query, key, value, *args, **kwargs)

    ops.scaled_dot_product_attention = attention


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
