"""Generate a black-and-white illustration with BandW Manga on MLU590."""

from tianyi.platforms.MLU_590.sdxl_philox import run

if __name__ == "__main__":
    run("bandw_manga", __doc__)
