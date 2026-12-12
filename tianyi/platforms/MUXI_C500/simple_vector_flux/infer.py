"""Generate images with Simple Vector Flux v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.simple_vector_flux.infer", run_name="__main__")
