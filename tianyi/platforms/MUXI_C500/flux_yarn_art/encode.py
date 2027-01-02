"""Encode FLUX Yarn Art prompts with the BF16 T5 encoder on CPU."""

import argparse
import json
from pathlib import Path

import torch
from transformers import T5EncoderModel, T5TokenizerFast

from tianyi.models import modelscope_files


@torch.inference_mode()
def encode(prompts, output):
    models = Path(modelscope_files.__file__).parent
    config = json.loads((models / "flux_yarn_art/config.json").read_text())
    bases = json.loads((models / "lora_bases.json").read_text())
    base = modelscope_files.download_files(**bases[config["base"]]["checkpoint"])
    tokenizer = T5TokenizerFast.from_pretrained(base / "tokenizer_2")
    model = T5EncoderModel.from_pretrained(
        base / "text_encoder_2", torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()

    embeddings = {}
    for prompt in prompts:
        tokens = tokenizer(
            [prompt],
            padding="max_length",
            max_length=config["sampling"]["max_sequence_length"],
            truncation=True,
            return_tensors="pt",
        )
        embeddings[prompt] = model(input_ids=tokens.input_ids).last_hidden_state
    torch.save(embeddings, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    args, _ = parser.parse_known_args()
    prompts = [args.prompt]
    if args.requests is not None:
        prompts = [
            json.loads(line)["prompt"]
            for line in args.requests.read_text().splitlines()
        ]
    encode(prompts, args.embeddings)
