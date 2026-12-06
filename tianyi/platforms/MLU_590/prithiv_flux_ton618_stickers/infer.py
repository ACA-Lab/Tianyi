"""Run Ton618 Only Stickers LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("prithiv_flux_ton618_stickers", __doc__)
