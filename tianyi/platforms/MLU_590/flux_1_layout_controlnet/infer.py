"""Generate RGB images from semantic layouts on MLU590."""

from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.controlnet import configure

SDPA = F.scaled_dot_product_attention


def attention(query, key, value, *args, **kwargs):
    if (
        query.device.type == "mlu"
        and query.shape[-2] >= 1000
        and query.shape[-1] <= 256
    ):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return SDPA(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                *args,
                **kwargs,
            )
    return SDPA(query, key, value, *args, **kwargs)


def main():
    configure()
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.flux_1_layout_controlnet.infer import main as infer
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables

    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    F.scaled_dot_product_attention = attention
    infer(offload_device="mlu:0")


if __name__ == "__main__":
    main()
