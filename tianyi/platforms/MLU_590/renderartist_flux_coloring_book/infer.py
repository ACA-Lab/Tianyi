"""Generate an image with FLUX Coloring Book on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("renderartist_flux_coloring_book", __doc__)
