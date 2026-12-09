"""Generate images with QuantStack Qwen-Image-Distill Q6_K on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.quantstack_qwen_image_distill_q6_k.infer",
        run_name="__main__",
        alter_sys=True,
    )
