"""Run SD 1.5 ControlNet HED on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sd_controlnet_hed_coco25.infer",
        run_name="__main__",
        alter_sys=True,
    )
