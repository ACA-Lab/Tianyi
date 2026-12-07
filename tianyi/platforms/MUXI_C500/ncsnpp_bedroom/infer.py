"""Generate bedroom images with Google's NCSN++ sampler on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.ncsnpp_bedroom.infer", run_name="__main__", alter_sys=True
    )
