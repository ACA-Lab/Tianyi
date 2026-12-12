"""Generate images from line drawings with the TencentARC SDXL adapter on C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.t2i_adapter_lineart_sdxl.infer", run_name="__main__")
