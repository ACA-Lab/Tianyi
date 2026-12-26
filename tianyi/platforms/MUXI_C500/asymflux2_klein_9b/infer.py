"""Generate images with AsymFLUX.2 Klein 9B on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.asymflux2_klein_9b.infer", run_name="__main__", alter_sys=True
    )
