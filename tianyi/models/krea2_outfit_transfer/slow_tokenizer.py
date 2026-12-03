"""Export Krea's pinned tokenizer.json to the Qwen2 BPE files used by the run."""

import json


def export_tokenizer(source, target):
    tokenizer = json.loads((source / "tokenizer.json").read_text())
    config = json.loads((source / "tokenizer_config.json").read_text())
    extra_tokens = config.pop("extra_special_tokens")
    special = {key: config[key] for key in ("eos_token", "pad_token")}
    special["additional_special_tokens"] = [
        token for token in extra_tokens if token not in special.values()
    ]
    added = {entry["content"]: entry["id"] for entry in tokenizer["added_tokens"]}
    for filename, values in (
        ("added_tokens.json", added),
        ("tokenizer_config.json", config),
        ("special_tokens_map.json", special),
    ):
        (target / filename).write_text(
            json.dumps(values, ensure_ascii=False, indent=2) + "\n"
        )
    model = tokenizer["model"]
    (target / "vocab.json").write_text(
        json.dumps(model["vocab"], ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    merges = [" ".join(pair) for pair in model["merges"]]
    (target / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n")
