"""Generate portraits with R3GAN FFHQ 64 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.r3gan_ffhq64.infer", run_name="__main__", alter_sys=True)
