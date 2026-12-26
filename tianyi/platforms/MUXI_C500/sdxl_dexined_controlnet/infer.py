"""Generate an SDXL image from a DexiNed edge map on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sdxl_dexined_controlnet.infer", run_name="__main__")
