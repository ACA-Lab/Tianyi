"""Edit RGB images with the FP16 Kolors pipeline on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.kolors_img2img.infer", run_name="__main__")
