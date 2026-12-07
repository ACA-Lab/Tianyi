"""Score images against candidate text with MetaCLIP H/14 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.metaclip_h14.infer", run_name="__main__", alter_sys=True)
