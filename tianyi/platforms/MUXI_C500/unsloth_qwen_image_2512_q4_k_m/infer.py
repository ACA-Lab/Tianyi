"""Generate with Unsloth Qwen-Image-2512 Q4_K_M on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.unsloth_qwen_image_2512_q4_k_m.infer", run_name="__main__"
    )
