"""Run Woolitize 768 SD 1.5 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("woolitize", __doc__)
