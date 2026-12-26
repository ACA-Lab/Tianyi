"""Transfer a person's appearance to a reference pose on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.leffa.infer", run_name="__main__", alter_sys=True)
