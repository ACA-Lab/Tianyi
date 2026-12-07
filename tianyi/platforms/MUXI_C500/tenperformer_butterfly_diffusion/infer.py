"""Generate Tenperformer DDPM butterfly images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.tenperformer_butterfly_diffusion.infer",
        run_name="__main__",
        alter_sys=True,
    )
