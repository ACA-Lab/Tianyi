"""Generate images with Midjourney Graffiti on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    run("midjourney_graffiti", __doc__, generator_device="cpu")
