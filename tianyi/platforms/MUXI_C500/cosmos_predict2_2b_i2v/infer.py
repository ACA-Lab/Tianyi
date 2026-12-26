"""Animate an image with Cosmos Predict2 2B Video2World on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.cosmos_predict2_2b_i2v.infer", run_name="__main__")
