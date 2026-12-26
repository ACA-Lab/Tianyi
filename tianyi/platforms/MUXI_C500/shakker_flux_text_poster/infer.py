"""Generate posters with the Shakker FLUX Text Poster LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.shakker_flux_text_poster.infer", run_name="__main__")
