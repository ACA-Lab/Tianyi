"""Generate images with Qwen-Image HeadshotX on MLU590."""

from tianyi.platforms.MLU_590.qwen_image_lora import run

if __name__ == "__main__":
    run("qwen_image_headshotx", __doc__)
