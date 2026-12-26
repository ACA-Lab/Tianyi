"""Edit an RGB image with SDXL InstructPix2Pix on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sdxl_instructpix2pix_768.infer",
        run_name="__main__",
        alter_sys=True,
    )
