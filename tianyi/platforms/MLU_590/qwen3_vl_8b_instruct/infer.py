"""Describe an image with Qwen3-VL 8B Instruct on MLU590."""

from transformers import Qwen3VLForConditionalGeneration

from tianyi.platforms.MLU_590.qwen_caption import run

if __name__ == "__main__":
    run("qwen3_vl_8b_instruct", Qwen3VLForConditionalGeneration, __doc__, strict=True)
