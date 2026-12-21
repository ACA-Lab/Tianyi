"""Generate AnyFlow Wan 14B videos on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.anyflow_wan_14b.infer", run_name="__main__")
