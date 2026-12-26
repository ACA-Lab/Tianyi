"""Run the shared OmniGen v1 editor on a MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.omnigen_v1.infer", run_name="__main__")
