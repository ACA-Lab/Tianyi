"""Generate synchronized video and audio with LTX-2.3 Split Distilled on C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ltx23_split_distilled.infer", run_name="__main__")
