"""Complete a raw question with the publisher's Mistral language model."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(device="cuda:0"):
    directory = snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        torch_dtype=torch.float16,
        device_map={"": device},
        use_safetensors=True,
    )
    return tokenizer, model.eval()


@torch.inference_mode()
def complete(tokenizer, model, question, seed):
    torch.manual_seed(seed)
    inputs = tokenizer(question + "\n", return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=96,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=1316)
    args = parser.parse_args()
    print(complete(*load(device), args.prompt, args.seed))


if __name__ == "__main__":
    main()
