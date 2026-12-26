"""Generate images with Simple Vector Flux v2 on MLU590."""

from tianyi.platforms.MLU_590.flux_dev_lora import run

if __name__ == "__main__":
    run("simple_vector_flux", __doc__)
