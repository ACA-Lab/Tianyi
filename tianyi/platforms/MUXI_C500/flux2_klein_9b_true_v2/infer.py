"""Run FLUX.2 Klein 9B True V2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux2_klein_9b_true_v2.infer", run_name="__main__")
