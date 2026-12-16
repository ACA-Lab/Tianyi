"""Generate tarot cards with the Ton618 FLUX LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("prithiv_flux_ton618_tarot", __doc__)
