"""Generate an image with Unico Castagna 2.0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.unico_castagna_2.infer", run_name="__main__")
