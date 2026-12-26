"""Generate images with The Point Flux on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.the_point_flux.infer", run_name="__main__")
