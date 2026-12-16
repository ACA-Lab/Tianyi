"""Generate images with the FLUX Vintage Ads LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.multimodalart_flux_vintage_ads.infer", run_name="__main__"
    )
