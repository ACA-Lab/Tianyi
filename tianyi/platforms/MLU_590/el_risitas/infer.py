"""Run El Risitas on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import PNDMScheduler

    run_pretrained("el_risitas", __doc__, scheduler=PNDMScheduler)
