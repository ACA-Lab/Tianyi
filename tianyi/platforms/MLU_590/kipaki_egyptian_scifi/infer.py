"""Generate an image with the Kipaki Egyptian Sci-Fi embedding on MLU590."""

from tianyi.platforms.MLU_590.sd21_textual_inversion import run

if __name__ == "__main__":
    run("kipaki_egyptian_scifi", __doc__)
