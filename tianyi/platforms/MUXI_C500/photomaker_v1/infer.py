"""Run PhotoMaker V1 with the A100 identity adapter and sampling settings."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.photomaker_v1.infer", run_name="__main__")
