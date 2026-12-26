"""Run XLabs FLUX ControlNet Canny v3 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.xlabs_flux_controlnet_canny_v3.infer",
        run_name="__main__",
        alter_sys=True,
    )
