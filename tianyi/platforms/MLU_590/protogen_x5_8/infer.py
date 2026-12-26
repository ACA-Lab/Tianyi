"""Run Protogen x5.8 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("protogen_x5_8", __doc__)
