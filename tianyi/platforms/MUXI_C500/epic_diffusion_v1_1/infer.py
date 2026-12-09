"""Generate images with Epic Diffusion v1.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.epic_diffusion_v1_1.infer", run_name="__main__")
