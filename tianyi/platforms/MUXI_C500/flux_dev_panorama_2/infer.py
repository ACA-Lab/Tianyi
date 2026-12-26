"""Generate images with FLUX Dev Panorama LoRA 2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_dev_panorama_2.infer", run_name="__main__")
