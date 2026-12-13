"""Animate a reference image with Wan2.1 I2V FusionX Q6_K on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wan21_i2v_fusionx_q6_k.infer", run_name="__main__")
