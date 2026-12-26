"""Outpaint a 360° panorama with FLUX.2 Klein Base 9B on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.klein_9b_360_erp_outpaint.infer", run_name="__main__")
