"""Run Diffusion Fashion on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("diffusion_fashion", __doc__)
