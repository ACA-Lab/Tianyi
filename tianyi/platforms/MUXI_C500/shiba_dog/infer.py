"""Generate images with Shiba Dog on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.shiba_dog.infer", run_name="__main__")
