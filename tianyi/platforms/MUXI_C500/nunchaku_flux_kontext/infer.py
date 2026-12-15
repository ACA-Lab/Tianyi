"""Run the Nunchaku FLUX.1 Kontext workflow with MetaX INT4 projections."""

from runpy import run_module

from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.transformer import install

if __name__ == "__main__":
    install()
    run_module("tianyi.models.nunchaku_flux_kontext.infer", run_name="__main__")
