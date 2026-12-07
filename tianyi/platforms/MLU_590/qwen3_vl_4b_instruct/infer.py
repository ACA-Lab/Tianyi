"""Describe an image with Qwen3-VL 4B Instruct on MLU590."""

from transformers import Qwen3VLForConditionalGeneration

from tianyi.platforms.MLU_590.qwen_caption import run

if __name__ == "__main__":
    run("qwen3_vl_4b_instruct", Qwen3VLForConditionalGeneration, __doc__)
