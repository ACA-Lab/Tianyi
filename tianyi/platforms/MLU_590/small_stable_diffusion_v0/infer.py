"""Run Small Stable Diffusion v0 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("small_stable_diffusion_v0", __doc__)
