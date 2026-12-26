"""Start the two-expert Wan2.2 workflow on MLU590."""

from tianyi.platforms.MLU_590.comfy_unipc import install, solve_on_cpu
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan_gguf_attention import enable_long_self_attention


def prepare_wan():
    enable_long_self_attention(require_strided=True)
    install(solve_on_cpu)


if __name__ == "__main__":
    run(prepare_wan)
