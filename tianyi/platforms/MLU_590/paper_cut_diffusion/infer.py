"""Run Stable Diffusion PaperCut on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    from diffusers import PNDMScheduler

    run_pretrained("paper_cut_diffusion", __doc__, scheduler=PNDMScheduler)
