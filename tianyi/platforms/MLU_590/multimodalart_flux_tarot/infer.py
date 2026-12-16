"""Generate tarot illustrations with FLUX Tarot v1 on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("multimodalart_flux_tarot", __doc__)
