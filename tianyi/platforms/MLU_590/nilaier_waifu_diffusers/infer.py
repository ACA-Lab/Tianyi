"""Run Nilaier Waifu Diffusers on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("nilaier_waifu_diffusers", __doc__)
