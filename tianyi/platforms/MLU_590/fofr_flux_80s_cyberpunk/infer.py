"""Generate an image with FLUX 80s Cyberpunk on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("fofr_flux_80s_cyberpunk", __doc__)
