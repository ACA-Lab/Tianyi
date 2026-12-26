"""Generate images with FLUX Seamless Texture LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_seamless_texture.infer", run_name="__main__")
