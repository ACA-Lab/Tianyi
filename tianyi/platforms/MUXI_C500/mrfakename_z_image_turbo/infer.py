"""Generate images with Z-Image-Turbo (mrfakename) on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.mrfakename_z_image_turbo.infer", run_name="__main__")
