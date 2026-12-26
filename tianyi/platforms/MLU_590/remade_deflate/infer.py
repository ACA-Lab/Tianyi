"""Animate a reference image with the Remade Deflate Wan2.1 LoRA."""

from tianyi.platforms.MLU_590.comfy_wan_camera import run_cached

if __name__ == "__main__":
    run_cached("remade_deflate", __doc__, cache_gib=32)
