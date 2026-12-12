"""Generate images from line maps with PromeAI FLUX ControlNet on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.promeai_flux_lineart_controlnet.infer", run_name="__main__"
    )
