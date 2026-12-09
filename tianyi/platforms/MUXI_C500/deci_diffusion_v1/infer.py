"""Generate images with DeciDiffusion v1.0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.deci_diffusion_v1.infer", run_name="__main__")
