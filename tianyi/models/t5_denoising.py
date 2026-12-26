"""Greedy decoding for T5-family span denoisers."""

import argparse
import json

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


def load_checkpoint(config, model_class, device="cuda"):
    directory = snapshot_download(**json.loads(config.read_text()))
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = (
        model_class.from_pretrained(directory, torch_dtype=torch.bfloat16)
        .to(device)
        .eval()
    )
    return tokenizer, model


@torch.inference_mode()
def generate(model, token_ids, *, max_new_tokens=16):
    inputs = torch.tensor([token_ids], device=model.device)
    return model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )[0].tolist()


def main(load, *, max_new_tokens=16):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        required=True,
        help="Text containing a missing span marked with <extra_id_0>.",
    )
    args = parser.parse_args()
    tokenizer, model = load()
    prediction = generate(
        model, tokenizer(args.text).input_ids, max_new_tokens=max_new_tokens
    )
    print(tokenizer.decode(prediction))
