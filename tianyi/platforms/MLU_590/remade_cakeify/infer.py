"""Animate a reference image with the Remade Cakeify LoRA on MLU590."""

from tianyi.platforms.MLU_590.wan21_square import run

if __name__ == "__main__":
    run("remade_cakeify", __doc__)
