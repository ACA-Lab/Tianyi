"""Generate a video with LTX-2.3 Dev Q4_K_M on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ltx23_dev_gguf.infer", run_name="__main__")
