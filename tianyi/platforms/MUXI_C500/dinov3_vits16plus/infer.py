"""Extract a DINOv3 ViT-S/16+ CLS embedding on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.dinov3_vits16plus.infer", run_name="__main__", alter_sys=True
    )
