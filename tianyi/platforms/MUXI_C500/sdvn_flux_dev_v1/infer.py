"""Generate images with the StableDiffusionVN FLUX Dev v1 checkpoint on C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sdvn_flux_dev_v1.infer", run_name="__main__")
