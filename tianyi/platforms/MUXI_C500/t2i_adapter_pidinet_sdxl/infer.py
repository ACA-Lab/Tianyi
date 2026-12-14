"""Generate sketch-conditioned SDXL images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.t2i_adapter_pidinet_sdxl.infer", run_name="__main__")
