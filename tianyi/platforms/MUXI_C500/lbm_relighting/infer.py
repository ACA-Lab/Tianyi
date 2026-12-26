"""Relight a composite image with LBM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.lbm_relighting.infer", run_name="__main__", alter_sys=True
    )
