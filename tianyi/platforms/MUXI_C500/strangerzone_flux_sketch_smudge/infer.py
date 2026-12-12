"""Generate an image with the FLUX Sketch Smudge LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.strangerzone_flux_sketch_smudge.infer", run_name="__main__"
    )
