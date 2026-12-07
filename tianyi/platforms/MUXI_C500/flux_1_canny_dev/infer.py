"""Generate a FLUX.1 Canny image from a caption and edge map on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.flux_1_canny_dev.infer", run_name="__main__", alter_sys=True
    )
