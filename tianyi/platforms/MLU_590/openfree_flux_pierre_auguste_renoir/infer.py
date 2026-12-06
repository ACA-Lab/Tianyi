"""Run FLUX Pierre-Auguste Renoir LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("openfree_flux_pierre_auguste_renoir", __doc__)
