"""Generate face images with Google's CelebA-HQ DDPM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.google_ddpm_celebahq.infer", run_name="__main__", alter_sys=True
    )
