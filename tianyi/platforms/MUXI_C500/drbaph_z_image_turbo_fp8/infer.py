"""Generate images with DrBaph Z-Image-Turbo FP8 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.drbaph_z_image_turbo_fp8.infer", run_name="__main__")
