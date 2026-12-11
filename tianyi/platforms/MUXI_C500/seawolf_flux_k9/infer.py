"""Generate images with Seawolf's K9 FLUX.1 LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.seawolf_flux_k9.infer", run_name="__main__", alter_sys=True
    )
