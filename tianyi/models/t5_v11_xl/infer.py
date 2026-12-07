"""Reconstruct masked spans with T5 v1.1 XL."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import T5ForConditionalGeneration, T5Tokenizer

from tianyi.models.t5_denoising import main


def load(device="cuda"):
    directory = snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )
    tokenizer = T5Tokenizer.from_pretrained(directory)
    model = T5ForConditionalGeneration.from_pretrained(
        directory, torch_dtype=torch.float32, use_safetensors=False
    )
    return tokenizer, model.to(device).eval()


if __name__ == "__main__":
    main(load, max_new_tokens=128)
