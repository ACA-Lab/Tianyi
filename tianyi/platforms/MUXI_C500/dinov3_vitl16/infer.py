"""Extract a DINOv3 ViT-L/16 CLS embedding on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.dinov3_vitl16.infer", run_name="__main__", alter_sys=True)
