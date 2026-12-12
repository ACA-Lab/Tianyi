"""Run the SD 1.5 ControlNet inpainting pipeline on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.controlnet_sd15_inpaint.infer",
        run_name="__main__",
        alter_sys=True,
    )
