"""Generate Wan2.2 A14B videos from the NVFP4 checkpoint on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.nvidia_wan22_t2v_a14b_nvfp4.infer", run_name="__main__")
