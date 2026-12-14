"""Generate images with the FLUX 2D Game Assets LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_2d_game_assets.infer", run_name="__main__")
