"""Describe an image with Qwen2.5-VL 7B Instruct on MLU590."""

from transformers import Qwen2_5_VLForConditionalGeneration

from tianyi.platforms.MLU_590.qwen_caption import run

if __name__ == "__main__":
    run(
        "qwen25_vl_7b_instruct",
        Qwen2_5_VLForConditionalGeneration,
        __doc__,
        strict=True,
    )
