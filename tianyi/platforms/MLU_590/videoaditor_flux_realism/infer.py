"""Generate an image with VideoAditor FLUX Realism on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("videoaditor_flux_realism", __doc__)
