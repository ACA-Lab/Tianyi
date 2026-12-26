"""Run UltraFlux-v1 inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ultraflux_v1.infer", run_name="__main__", alter_sys=True)
