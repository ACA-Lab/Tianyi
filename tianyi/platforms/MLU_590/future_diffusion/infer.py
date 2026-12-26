"""Generate images with Future Diffusion on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    run("future_diffusion", __doc__, generator_device="cpu")
