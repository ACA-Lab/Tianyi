"""Run Benjamin Paine SD 1.5 Inpainting on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.benjamin_paine_sd15_inpainting.infer", run_name="__main__"
    )
