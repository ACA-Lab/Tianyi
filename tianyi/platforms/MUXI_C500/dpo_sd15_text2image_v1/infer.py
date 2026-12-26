"""Generate Diffusion-DPO SD1.5 images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.dpo_sd15_text2image_v1.infer",
        run_name="__main__",
        alter_sys=True,
    )
