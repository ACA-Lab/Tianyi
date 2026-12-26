"""Run PaperCutCraft v1 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("papercutcraft_v1", __doc__)
