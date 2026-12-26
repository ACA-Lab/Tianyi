"""Generate Lambda Stable Diffusion image variations with PNDM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sd_image_variations.infer", run_name="__main__", alter_sys=True
    )
