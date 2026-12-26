"""Run AbsoluteReality v1.8.1 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("absolute_reality_v1_8_1", __doc__)
