"""Generate an image with the CandyPunk embedding on MLU590."""

from tianyi.platforms.MLU_590.sd21_textual_inversion import run

if __name__ == "__main__":
    run("candy_punk", __doc__)
