"""Generate a camera zoom-in with AnimateDiff on MLU590."""

from tianyi.platforms.MLU_590.animatediff import run

if __name__ == "__main__":
    run("animatediff_lora_zoom_in")
