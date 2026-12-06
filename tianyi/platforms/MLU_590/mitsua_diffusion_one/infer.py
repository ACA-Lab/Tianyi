"""Run Mitsua Diffusion One on MLU590."""

from diffusers import PNDMScheduler

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("mitsua_diffusion_one", __doc__, scheduler=PNDMScheduler)
