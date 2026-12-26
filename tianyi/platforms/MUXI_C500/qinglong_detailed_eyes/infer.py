"""Generate images with Qinglong Detailed Eyes on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.qinglong_detailed_eyes.infer", run_name="__main__")
