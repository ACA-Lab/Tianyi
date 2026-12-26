"""Generate images with Kohbanye Pixel Art Style on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    run("kohbanye_pixel_art_style", __doc__, generator_device="cpu")
