"""Generate images with Leonardo AI Style Illustration on MLU590."""

from tianyi.platforms.MLU_590.sdxl_base_lora import run

if __name__ == "__main__":
    run("leonardo_ai_style_illustration_trigger", __doc__)
