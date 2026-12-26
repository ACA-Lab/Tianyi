"""Generate images with Cosmos on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.cosmos.infer", run_name="__main__")
