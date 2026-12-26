"""Generate images with FLUX Game Assets v2 LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_game_assets_v2.infer", run_name="__main__")
