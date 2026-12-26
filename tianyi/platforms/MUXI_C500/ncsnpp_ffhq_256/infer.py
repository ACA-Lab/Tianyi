"""Generate portraits with Google's NCSN++ FFHQ model on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.ncsnpp_ffhq_256.infer", run_name="__main__", alter_sys=True
    )
