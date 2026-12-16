"""Generate a COCO image from a semantic segmentation map on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.controlnet_sd15_seg_coco25.infer", run_name="__main__")
