"""Generate from a caption and a MiDaS depth map on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.diffusers_depth_sdxl.infer",
        run_name="__main__",
        alter_sys=True,
    )
