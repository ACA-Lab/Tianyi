"""Animate a reference image with Wan2.2 I2V A14B Lightning on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wan22_i2v_lightning_a14b.infer", run_name="__main__")
