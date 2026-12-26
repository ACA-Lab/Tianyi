"""Generate an image from a pose map with SD 1.5 ControlNet on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.controlnet_sd15_openpose_coco25.infer", run_name="__main__"
    )
