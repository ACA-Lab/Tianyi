"""Run SD WikiArt v2 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import PNDMScheduler

    run_pretrained("sd_wikiart_v2", __doc__, scheduler=PNDMScheduler)
