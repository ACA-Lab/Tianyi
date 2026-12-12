"""Generate images with Foto Assisted Diffusion v0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.foto_assisted_diffusion_v0.infer", run_name="__main__")
