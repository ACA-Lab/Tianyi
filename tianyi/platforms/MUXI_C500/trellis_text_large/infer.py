"""Generate a mesh from text with TRELLIS Text Large on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.trellis_text_large.infer", run_name="__main__")
