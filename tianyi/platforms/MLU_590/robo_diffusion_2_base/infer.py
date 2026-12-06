"""Run Robo Diffusion 2 Base on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("robo_diffusion_2_base", __doc__)
