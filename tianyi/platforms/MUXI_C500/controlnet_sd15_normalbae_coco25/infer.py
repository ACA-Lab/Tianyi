"""Generate an image from an RGB normal map with SD 1.5 ControlNet 1.1 NormalBae on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.controlnet_sd15_normalbae_coco25.infer", run_name="__main__"
    )
