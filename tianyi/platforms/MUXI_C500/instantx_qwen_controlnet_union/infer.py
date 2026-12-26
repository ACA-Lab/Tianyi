"""Generate images from Canny edges with InstantX Qwen ControlNet Union on C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.instantx_qwen_controlnet_union.infer", run_name="__main__"
    )
