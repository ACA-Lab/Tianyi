"""Generate portraits from a face and clothing mask on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.storymaker.infer", run_name="__main__")
