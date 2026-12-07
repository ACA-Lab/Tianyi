"""Describe an image with LLaVA Llama 3 8B v1.1 on MetaX C500."""

from transformers import AutoProcessor, CLIPImageProcessor

from tianyi.models.captioning import run_cli
from tianyi.models.llava_llama3_8b_v11 import infer


def load_processor(repo_id, **source):
    processor = AutoProcessor.from_pretrained(repo_id, **source, use_fast=True)
    processor.image_processor = CLIPImageProcessor.from_pretrained(repo_id, **source)
    return processor


def load(config):
    return infer.load(config, load_processor=load_processor)


if __name__ == "__main__":
    run_cli(load, infer.CONFIG, __doc__)
