"""Use fused MLU attention for MoviiGen's 81-frame Wan latent."""

import os


def prepare_wan():
    import comfy.model_management as management
    import comfy.ops
    import torch

    attention = comfy.ops.scaled_dot_product_attention

    def wan_attention(q, k, v, *args, **kwargs):
        if (
            q.device.type == "mlu"
            and q.dtype == torch.float16
            and q.shape == k.shape == v.shape
            and q.shape[1:] == (40, 75600, 128)
        ):
            # RoPE leaves the head dimension strided on Q and K.
            with torch.backends.mlu.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=True,
                enable_cudnn=False,
            ):
                return attention(q.contiguous(), k.contiguous(), v, *args, **kwargs)
        return attention(q, k, v, *args, **kwargs)

    comfy.ops.scaled_dot_product_attention = wan_attention
    management.synchronize = torch.mlu.synchronize


if __name__ == "__main__":
    os.environ["TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE"] = "0"
    from tianyi.platforms.MLU_590.comfy_z_image_server import run

    run(prepare_wan)
