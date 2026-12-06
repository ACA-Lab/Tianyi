"""Run FLUX Product Design on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("multimodalart_product_design", __doc__)
