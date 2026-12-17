"""Run Wan self-attention with the MLU Flash Attention kernel."""

from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    import comfy.ops

    install(solve_on_cpu)
    attention = comfy.ops.scaled_dot_product_attention
    # The 81-frame latent has 21 temporal positions and 52 × 30 spatial tokens.
    tokens = 21 * 52 * 30

    def wan_attention(q, k, v, *args, **kwargs):
        if q.shape[1:] == (40, tokens, 128) and k.shape == v.shape == q.shape:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(
                    q.contiguous(), k.contiguous(), v.contiguous(), *args, **kwargs
                )
        return attention(q, k, v, *args, **kwargs)

    comfy.ops.scaled_dot_product_attention = wan_attention


if __name__ == "__main__":
    run(prepare)
