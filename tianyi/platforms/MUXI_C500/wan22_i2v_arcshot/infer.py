"""Generate a camera arc from a reference image on MetaX C500."""

from runpy import run_module

from comfy.cli_args import args

if __name__ == "__main__":
    args.disable_dynamic_vram = True
    run_module("tianyi.models.wan22_i2v_arcshot.infer", run_name="__main__")
