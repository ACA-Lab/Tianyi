"""Generate images with Furry Diffusion on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("furry_diffusion", __doc__)
