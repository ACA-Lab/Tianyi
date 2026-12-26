"""Run Realistic Vision v5.1 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import PNDMScheduler

    run_pretrained("realistic_vision_v51", __doc__, scheduler=PNDMScheduler)
