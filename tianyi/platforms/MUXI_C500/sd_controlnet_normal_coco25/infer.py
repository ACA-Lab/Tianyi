"""Generate an image from an RGB normal map with SD 1.5 ControlNet on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sd_controlnet_normal_coco25.infer", run_name="__main__")
