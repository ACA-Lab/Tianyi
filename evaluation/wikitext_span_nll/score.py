"""Score the masked targets of the first 100 eligible WikiText-103 raw test rows."""

import argparse
import json
import math
import random
from importlib import import_module
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.nn.functional import cross_entropy

from tianyi.models.t5_denoising import generate


def examples(tokenizer, parquet):
    texts = pq.read_table(parquet, columns=["text"]).column("text")
    for index, raw in enumerate(texts):
        text = raw.as_py().strip()
        if text:
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if len(ids) >= 8:
                yield index, ids[:512]


def segment_lengths(count, spans, rng):
    boundaries = np.arange(1, count)
    rng.shuffle(boundaries)
    return np.diff([0, *np.sort(boundaries[: spans - 1]), count]).tolist()


def mask_spans(ids, seed, tokenizer):
    rng = np.random.RandomState(seed)
    noise = min(len(ids) - 1, max(1, round(len(ids) * 0.15)))
    visible = len(ids) - noise
    spans = min(noise, visible, max(1, round(noise / 3)))
    masked_lengths = segment_lengths(noise, spans, rng)
    visible_lengths = segment_lengths(visible, spans, rng)
    inputs, labels = [], []
    offset = 0
    for i, (keep, mask) in enumerate(zip(visible_lengths, masked_lengths)):
        sentinel = tokenizer.convert_tokens_to_ids(f"<extra_id_{i}>")
        inputs.extend(ids[offset : offset + keep])
        offset += keep
        inputs.append(sentinel)
        labels.append(sentinel)
        labels.extend(ids[offset : offset + mask])
        offset += mask
    return inputs + [tokenizer.eos_token_id], labels + [tokenizer.eos_token_id]


def summarize(rows):
    tokens = sum(len(r["target_ids"]) for r in rows)
    mean_nll = sum(r["loss_sum_nats"] for r in rows) / tokens
    return {
        "sample_count": len(rows),
        "target_token_count": tokens,
        "span_denoising_mean_token_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "teacher_forced_token_accuracy": sum(r["correct_tokens"] for r in rows)
        / tokens,
    }


@torch.inference_mode()
def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    parquet = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1/test/0000.parquet",
        repo_type="dataset",
        revision="3f68cd45302c7b4b532d933e71d9e6e54b1c7d5e",
    )
    torch.set_num_threads(8)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if model_package == "tianyi.models":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    tokenizer, model = import_module(f"{model_package}.{args.model}.infer").load()
    rows = []
    for pos, (index, ids) in enumerate(islice(examples(tokenizer, parquet), 100)):
        seed = 42 + pos
        inputs, targets = mask_spans(ids, seed, tokenizer)
        labels = torch.tensor([targets], device=model.device)
        logits = model(
            input_ids=torch.tensor([inputs], device=model.device), labels=labels
        ).logits.float()
        loss = cross_entropy(logits[0], labels[0], reduction="sum")
        rows.append(
            {
                "source_row_index": index,
                "seed": seed,
                "input_ids": inputs,
                "target_ids": targets,
                "loss_sum_nats": loss.item(),
                "correct_tokens": (logits.argmax(dim=-1) == labels).sum().item(),
                "greedy_ids": generate(model, inputs, max_new_tokens=128),
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_sample.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    metrics = summarize(rows)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
