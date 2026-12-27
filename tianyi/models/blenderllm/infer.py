"""Generate Blender Python from a CAD instruction."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

PROMPT_PREFIX = (
    "Write a Blender Python script using bpy to satisfy the following instruction. "
    "Output only Python code.\n"
)


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", help="CAD instruction")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--prompt requires --output")
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = config["checkpoint"]
    repo = checkpoint["repo_id"]
    revision = checkpoint["revision"]
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, torch_dtype=torch.bfloat16, device_map=device
    ).eval()

    for request in requests:
        set_seed(request["seed"])
        inputs = tokenizer(PROMPT_PREFIX + request["prompt"], return_tensors="pt").to(
            device
        )
        with torch.inference_mode():
            generated = model.generate(
                **inputs, **config["generation"], pad_token_id=tokenizer.eos_token_id
            )
        text = tokenizer.decode(
            generated[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
