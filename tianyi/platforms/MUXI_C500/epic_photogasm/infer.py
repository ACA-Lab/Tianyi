"""Generate images with epiCPhotoGasm on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.epic_photogasm.infer", run_name="__main__")
