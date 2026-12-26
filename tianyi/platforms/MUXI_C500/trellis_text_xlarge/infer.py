"""Generate a mesh from text with TRELLIS Text XLarge on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.trellis_text_xlarge.infer", run_name="__main__")
