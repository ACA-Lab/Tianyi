"""Generate images with Z-Image Distilled Lucis on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.z_image_distilled_lucis.infer",
        run_name="__main__",
        alter_sys=True,
    )
