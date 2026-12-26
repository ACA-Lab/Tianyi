"""Generate images with Wuli Qwen-Image-2512 Turbo 4-step on MLU590."""

from tianyi.platforms.MLU_590.wuli_qwen_image import run

if __name__ == "__main__":
    run("wuli_qwen_image_2512_turbo_4step", __doc__)
