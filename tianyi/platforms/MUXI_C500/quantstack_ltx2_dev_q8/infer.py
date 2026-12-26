"""Generate audio and video with QuantStack LTX-2 Dev Q8_0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.quantstack_ltx2_dev_q8.infer", run_name="__main__")
