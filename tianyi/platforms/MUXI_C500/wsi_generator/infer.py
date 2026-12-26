"""Generate unconditional histology patches on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wsi_generator.infer", run_name="__main__", alter_sys=True)
