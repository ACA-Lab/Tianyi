"""Generate depth-conditioned images with XLabs FLUX ControlNet on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.xlabs_flux_controlnet_depth_v3.infer", run_name="__main__"
    )
