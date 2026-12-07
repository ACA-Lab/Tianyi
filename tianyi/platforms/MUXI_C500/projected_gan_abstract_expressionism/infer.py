"""Generate abstract paintings with Projected GAN on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.projected_gan_abstract_expressionism.infer",
        run_name="__main__",
        alter_sys=True,
    )
