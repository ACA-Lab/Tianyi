"""Run the MIT HAN Lab SVDQuant FLUX.1 Fill workflow with MetaX INT4 projections."""

from runpy import run_module

from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.transformer import install

if __name__ == "__main__":
    install()
    run_module("tianyi.models.mit_svdq_int4_flux_fill.infer", run_name="__main__")
