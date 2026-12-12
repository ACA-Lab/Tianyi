"""Edit an RGB image with ControlNet InstructPix2Pix on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.controlnet_sd15_instructpix2pix.infer",
        run_name="__main__",
        alter_sys=True,
    )
