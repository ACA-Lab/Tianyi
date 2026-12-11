"""Outpaint a pinhole image into a 360-degree panorama on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.klein_360_erp_outpaint.infer", run_name="__main__")
