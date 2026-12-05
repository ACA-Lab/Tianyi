"""Run AbyssOrangeMix2 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import PNDMScheduler

    run_pretrained("abyss_orange_mix_2", __doc__, scheduler=PNDMScheduler)
