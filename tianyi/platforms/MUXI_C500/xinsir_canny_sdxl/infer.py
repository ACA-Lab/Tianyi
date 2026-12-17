"""Generate from a Canny edge map and caption on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.xinsir_canny_sdxl.infer",
        run_name="__main__",
        alter_sys=True,
    )
