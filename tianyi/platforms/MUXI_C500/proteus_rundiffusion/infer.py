"""Generate images with Proteus RunDiffusion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.proteus_rundiffusion.infer", run_name="__main__")
