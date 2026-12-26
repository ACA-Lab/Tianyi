"""Run Trinart Stable Diffusion v2 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("trinart_stable_diffusion_v2", __doc__)
