"""Generate images with the seawolf2357 FLUX.1-dev LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.seawolf2357_flux_lora.infer", run_name="__main__", alter_sys=True
    )
