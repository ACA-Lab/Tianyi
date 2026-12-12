"""Generate images with PRX 1024 T2I Beta on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.prx_1024_t2i_beta.infer", run_name="__main__")
