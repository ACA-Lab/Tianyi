"""Generate paintings with the FLUX Van Gogh LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("openfree_flux_van_gogh", __doc__)
