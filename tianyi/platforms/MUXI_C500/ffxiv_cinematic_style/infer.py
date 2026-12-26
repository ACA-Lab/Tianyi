"""Generate images with FFXIV Cinematic Style v1.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ffxiv_cinematic_style.infer", run_name="__main__")
