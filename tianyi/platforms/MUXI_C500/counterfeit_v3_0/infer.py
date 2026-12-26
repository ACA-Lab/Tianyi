"""Generate images with Counterfeit v3.0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.counterfeit_v3_0.infer",
        run_name="__main__",
        alter_sys=True,
    )
