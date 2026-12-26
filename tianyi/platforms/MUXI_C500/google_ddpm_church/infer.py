"""Generate LSUN church images with Google's DDPM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.google_ddpm_church.infer", run_name="__main__", alter_sys=True
    )
