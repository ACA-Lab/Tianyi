"""Generate anime faces with HugGAN StyleGAN on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.huggan_stylegan_animeface512.infer",
        run_name="__main__",
        alter_sys=True,
    )
