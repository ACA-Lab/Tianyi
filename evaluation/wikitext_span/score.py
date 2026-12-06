"""Build the frozen token spans and score each model's greedy reconstruction."""

import argparse
import json
import random
from importlib import import_module
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from tianyi.models.t5_denoising import generate


def examples(tokenizer, parquet, *, byte_level=False):
    eligible = []
    for row, text in enumerate(
        pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
    ):
        if text and text.strip():
            ids = tokenizer(
                text.strip(), add_special_tokens=False, truncation=True, max_length=512
            ).input_ids
            length = len(text.strip().encode("utf-8")) if byte_level else len(ids)
            if length >= 20:
                eligible.append((row, ids))
    return sorted(random.Random(42).sample(eligible, 100))


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, token in enumerate(reference, 1):
        current = [i]
        for j, guess in enumerate(prediction, 1):
            current.append(
                min(
                    current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != guess)
                )
            )
        previous = current
    return previous[-1]


def predicted_span(tokens, sent0, sent1, tokenizer):
    if tokens and tokens[0] == tokenizer.pad_token_id:
        tokens = tokens[1:]
    opened = sent0 in tokens
    start = tokens.index(sent0) + 1 if opened else 0
    span = []
    for token in tokens[start:]:
        if token in (sent0, sent1, tokenizer.eos_token_id):
            break
        span.append(token)
    return span, opened


def main(
    *, span_length=3, max_new_tokens=16, byte_level=False, model_package="tianyi.models"
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    parquet = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-103-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    tokenizer, model = import_module(f"{model_package}.{args.model}.infer").load()
    sent0, sent1 = tokenizer.convert_tokens_to_ids(["<extra_id_0>", "<extra_id_1>"])
    rows = []
    for position, (index, ids) in enumerate(
        examples(tokenizer, parquet, byte_level=byte_level)
    ):
        seed = 42 + position
        start = random.Random(seed).randrange(len(ids) - span_length + 1)
        target = ids[start : start + span_length]
        inputs = (
            ids[:start]
            + [sent0]
            + ids[start + span_length :]
            + [tokenizer.eos_token_id]
        )
        pred, opened = predicted_span(
            generate(model, inputs, max_new_tokens=max_new_tokens),
            sent0,
            sent1,
            tokenizer,
        )
        rows.append(
            dict(
                source_test_row=index,
                seed=seed,
                masked_start_token=start,
                target_token_ids=target,
                predicted_token_ids=pred,
                exact_match=pred == target,
                edit_distance=edit_distance(target, pred),
                predicted_open_sentinel=opened,
            )
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_sample.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    metrics = {
        "sample_count": len(rows),
        "masked_span_exact_match": sum(row["exact_match"] for row in rows) / len(rows),
        (
            "masked_span_byte_error_rate"
            if byte_level
            else "masked_span_token_error_rate"
        ): sum(row["edit_distance"] for row in rows)
        / sum(len(row["target_token_ids"]) for row in rows),
        "predicted_open_sentinel_rate": sum(
            row["predicted_open_sentinel"] for row in rows
        )
        / len(rows),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
