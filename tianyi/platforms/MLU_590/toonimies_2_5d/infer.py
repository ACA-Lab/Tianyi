"""Generate images with 2.5D Toonimies on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_single_file

if __name__ == "__main__":
    run_single_file("toonimies_2_5d", __doc__)
