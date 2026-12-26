"""Generate SVG-T2I images on MetaX C500 with the shared author sampler."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.svg_t2i.infer", run_name="__main__", alter_sys=True)
