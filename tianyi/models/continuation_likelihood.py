"""Score a continuation under a causal language model on one A100."""

import argparse
import json

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


def load_checkpoint(config_path, model_class):
    checkpoint = snapshot_download(**json.loads(config_path.read_text()))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = model_class.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    return tokenizer, model.to("cuda").eval()


@torch.inference_mode()
def log_likelihood(model, tokenizer, prompt, continuation):
    prefix = tokenizer(prompt, add_special_tokens=True).input_ids
    ids = tokenizer(prompt + " " + continuation, add_special_tokens=True).input_ids
    if ids[: len(prefix)] != prefix:
        raise ValueError("The continuation changes the tokenization of the prompt.")
    tokens = torch.tensor([ids], device="cuda")
    logits = model(tokens).logits[0, len(prefix) - 1 : -1].float()
    labels = tokens[0, len(prefix) :]
    return logits.log_softmax(dim=-1).gather(-1, labels[:, None]).sum().item()


def main(load):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--continuation", required=True)
    args = parser.parse_args()
    tokenizer, model = load()
    print(log_likelihood(model, tokenizer, args.prompt, args.continuation))
