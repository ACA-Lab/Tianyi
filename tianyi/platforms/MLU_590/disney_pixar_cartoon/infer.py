"""Run Disney Pixar Cartoon on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import PNDMScheduler

    run_pretrained("disney_pixar_cartoon", __doc__, scheduler=PNDMScheduler)
