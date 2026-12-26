"""Generate images with PaperCutCraft v1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.papercutcraft_v1.infer", run_name="__main__")
