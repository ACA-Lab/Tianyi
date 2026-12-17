"""Generate images with SVDQuant INT4 FLUX.1-dev on MetaX C500."""

from runpy import run_module

from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.transformer import install

if __name__ == "__main__":
    install()
    run_module("tianyi.models.svdq_int4_flux1_dev.infer", run_name="__main__")
