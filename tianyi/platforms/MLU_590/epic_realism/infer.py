"""Run epiCRealism on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import DDIMScheduler

    run_pretrained("epic_realism", __doc__, scheduler=DDIMScheduler)
