"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.instantx_qwen_controlnet_inpaint.infer",
        run_name="__main__",
        alter_sys=True,
    )
