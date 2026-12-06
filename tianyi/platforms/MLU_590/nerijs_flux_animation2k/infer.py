"""Run FLUX Animation2K on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("nerijs_flux_animation2k", __doc__)
