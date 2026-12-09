"""Animate three sparse contours with SparseCtrl Scribble on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.animatediff_sparsectrl_scribble.infer", run_name="__main__"
    )
