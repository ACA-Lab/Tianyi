"""Run Wan2.1 I2V's native ComfyUI graph on MLU590."""

from tianyi.platforms.MLU_590.comfy_unipc import install
from tianyi.platforms.MLU_590.comfy_wan_attention import (
    enable_contiguous_self_attention,
)
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.self_forcing import (
    enable_reflection_pad,
    solve_coefficients,
)

# 49 frames yield 13 latent frames. A 2×2 patch spans four latent pixels.
SELF_ATTENTION_SHAPE = (40, 13 * (1280 // 8) * (720 // 8) // 4, 128)


def prepare_wan():
    enable_contiguous_self_attention(SELF_ATTENTION_SHAPE)
    install(solve_coefficients)
    enable_reflection_pad()


if __name__ == "__main__":
    run(prepare_wan)
