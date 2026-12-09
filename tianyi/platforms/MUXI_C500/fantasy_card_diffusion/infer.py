"""Generate images with Fantasy Card Diffusion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.fantasy_card_diffusion.infer", run_name="__main__")
