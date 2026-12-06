import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer, T5EncoderModel


def load_encoder(*, device="cpu"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = config["repo_id"]
    revision = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=False)
    encoder = (
        T5EncoderModel.from_pretrained(
            source, revision=revision, torch_dtype=torch.bfloat16, device_map="cpu"
        )
        .eval()
        .to(device)
    )

    @torch.inference_mode()
    def encode(texts):
        batch = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config["max_length"],
        )
        hidden = encoder(**batch.to(device)).last_hidden_state.cpu().float()
        mask = batch["attention_mask"].unsqueeze(-1).cpu()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return normalize(pooled, dim=-1)

    return encode


def main(load=load_encoder):
    parser = argparse.ArgumentParser(
        description="Encode text with the XLabs FLUX T5 encoder"
    )
    parser.add_argument("--text", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vectors = load()(args.text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.save(output, vectors.numpy())


if __name__ == "__main__":
    main()
