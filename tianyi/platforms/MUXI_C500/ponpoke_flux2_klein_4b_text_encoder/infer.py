"""Generate images with the Ponpoke FLUX.2-klein-4B text encoder on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.ponpoke_flux2_klein_4b_text_encoder.infer", run_name="__main__"
    )
