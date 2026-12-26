"""Start native Wan2.2 TI2V with fused long self-attention on MLU590."""

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan_gguf_attention import enable_long_self_attention

if __name__ == "__main__":
    run(enable_long_self_attention)
