"""Animate a reference image with Remade Crane Up on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.remade_crane_up.infer", run_name="__main__", alter_sys=True
    )
