"""Run Mitsua Diffusion CC0 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("mitsua_diffusion_cc0", __doc__)
