"""Generate portraits with AWPortraitCN on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.shakker_awportrait_cn.infer", run_name="__main__")
