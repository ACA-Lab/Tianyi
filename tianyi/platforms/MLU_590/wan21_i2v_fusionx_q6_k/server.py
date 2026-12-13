"""Run the FusionX I2V graph with query chunks on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad
from tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.server import enable_mlu_streams


def prepare_attention(shape):
    from comfy import model_management, ops

    enable_mlu_streams(model_management)
    enable_reflection_pad()
    model_management.synchronize = torch.mlu.synchronize
    supports_fp64 = model_management.supports_fp64
    attention = ops.scaled_dot_product_attention

    def rotary_precision(device=None):
        return getattr(device, "type", None) != "mlu" and supports_fp64(device)

    def sliced_attention(q, k, v, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and q.device.type == "mlu"
            and q.shape == k.shape == v.shape == shape
        ):
            outputs = [
                attention(query, k, v, *args, **kwargs)
                for query in q.split(1024, dim=-2)
            ]
            return torch.cat(outputs, dim=-2)
        return attention(q, k, v, *args, **kwargs)

    model_management.supports_fp64 = rotary_precision
    ops.scaled_dot_product_attention = sliced_attention


def prepare():
    # Each of the 31 latent frames contributes 36 × 64 image patches.
    prepare_attention((1, 40, 31 * 36 * 64, 128))
    install_er_sde_cpu_schedule()


if __name__ == "__main__":
    run(prepare)
