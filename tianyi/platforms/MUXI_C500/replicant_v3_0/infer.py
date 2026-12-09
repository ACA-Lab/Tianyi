"""Generate images with Replicant v3.0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.replicant_v3_0.infer", run_name="__main__")
