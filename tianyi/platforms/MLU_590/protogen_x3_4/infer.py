"""Run Protogen x3.4 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("protogen_x3_4", __doc__)
