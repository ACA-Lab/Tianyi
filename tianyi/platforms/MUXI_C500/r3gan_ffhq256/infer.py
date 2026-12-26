"""Generate 256 × 256 portraits with R3GAN on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.r3gan_ffhq256.infer", run_name="__main__", alter_sys=True)
