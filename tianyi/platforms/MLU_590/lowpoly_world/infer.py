"""Run Lowpoly World on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("lowpoly_world", __doc__)
