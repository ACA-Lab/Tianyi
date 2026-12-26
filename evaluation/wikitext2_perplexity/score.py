"""Compute sliding-window perplexity over the first 100 nonempty WikiText-2 raw test rows."""

import argparse
import json
import math
from importlib import import_module
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.nn.functional import cross_entropy


def corpus(tokenizer, parquet):
    texts = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
    rows = islice(((i, text) for i, text in enumerate(texts) if text.strip()), 100)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    ids, owners = [tokenizer.bos_token_id], [-1]
    segments = {}
    for index, text in rows:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens + newline)
        owners.extend([index] * (len(tokens) + len(newline)))
        segments[index] = {
            "row_idx": index,
            "text_tokens": len(tokens),
            "scored_tokens_including_newline": len(tokens) + len(newline),
            "negative_log_likelihood_sum_nats": 0.0,
        }
    return ids, owners, segments


def windows(length):
    for previous in range(0, length, 512):
        end = min(previous + 512, length)
        yield max(0, end - 1024), max(1, previous), end


@torch.inference_mode()
def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    parquet = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    torch.set_num_threads(8)
    inference = import_module(f"tianyi.models.{args.model}.infer")
    tokenizer, model = inference.load(device)
    ids, owners, segments = corpus(tokenizer, parquet)
    tokens = torch.tensor(ids, device=device)
    total = 0.0
    for start, first, end in windows(len(ids)):
        logits = model(input_ids=tokens[None, start:end], use_cache=False).logits[0]
        predictions = logits[first - start - 1 : end - start - 1].float()
        losses = cross_entropy(predictions, tokens[first:end], reduction="none")
        for index, loss in zip(owners[first:end], losses.tolist(), strict=True):
            segments[index]["negative_log_likelihood_sum_nats"] += loss
            total += loss
        del logits, predictions, losses
    count = len(ids) - 1
    metrics = {
        "sample_count": len(segments),
        "scored_target_tokens": count,
        "total_nll_nats": total,
        "perplexity": math.exp(total / count),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_segment.jsonl").open("w") as file:
        for segment in segments.values():
            file.write(json.dumps(segment) + "\n")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    prompts = (
        "What is a large language model?",
        "Explain why water freezes at low temperatures.",
        "What are some common uses of a computer?",
    )
    completions = [
        {
            "prompt": prompt,
            "seed": seed,
            "continuation": inference.complete(tokenizer, model, prompt, seed),
        }
        for seed, prompt in enumerate(prompts, 1316)
    ]
    (args.output_dir / "qualitative_generations.json").write_text(
        json.dumps(completions, indent=2) + "\n"
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
