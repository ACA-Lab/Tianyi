"""Score images and texts with LAION CLIP ViT-H/14 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.laion_clip_h14.infer", run_name="__main__", alter_sys=True
    )
