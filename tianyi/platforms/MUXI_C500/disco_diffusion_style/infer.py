"""Generate images with Disco Diffusion Style on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.disco_diffusion_style.infer", run_name="__main__")
