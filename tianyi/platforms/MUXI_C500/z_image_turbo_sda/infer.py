"""Generate images with Z-Image-Turbo SDA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.z_image_turbo_sda.infer", run_name="__main__")
