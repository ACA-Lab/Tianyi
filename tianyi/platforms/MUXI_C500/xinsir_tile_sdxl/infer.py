"""Generate an image from a low-resolution tile and a prompt on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.xinsir_tile_sdxl.infer",
        run_name="__main__",
        alter_sys=True,
    )
