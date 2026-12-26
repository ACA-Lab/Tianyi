"""Generate an image with the FLUX Isometric 3D LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.strangerzone_flux_isometric_3d.infer", run_name="__main__"
    )
