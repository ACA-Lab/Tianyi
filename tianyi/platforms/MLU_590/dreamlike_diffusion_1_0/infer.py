"""Run Dreamlike Diffusion 1.0 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("dreamlike_diffusion_1_0", __doc__)
