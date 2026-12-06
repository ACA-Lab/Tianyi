"""Generate images with Raena Qwen-Image on MLU590."""

from tianyi.platforms.MLU_590.qwen_image_lora import run

if __name__ == "__main__":
    run("raena_qwen_image", __doc__)
