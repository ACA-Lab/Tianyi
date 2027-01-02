"""Encode FLUX prompts with the BF16 T5 encoder on CPU."""

import argparse
import json
from pathlib import Path

import torch

from tianyi.models import modelscope_files


@torch.inference_mode()
def encode(model_name, prompts, output):
    from transformers import T5EncoderModel, T5TokenizerFast

    torch.set_num_threads(16)
    models = Path(modelscope_files.__file__).parent
    config = json.loads((models / model_name / "config.json").read_text())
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
        embeddings[prompt] = model(
            input_ids=tokens.input_ids, return_dict=True
        ).last_hidden_state
    torch.save(embeddings, output)


def load_pipeline(config):
    from tianyi.models.diffusion_lora import load_pipeline as load_lora

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = load_lora(config)
    embeddings = torch.load("/assets/t5.pt", map_location="cpu", weights_only=True)

    def t5_embeddings(prompt, device=None, **kwargs):
        text = prompt if isinstance(prompt, str) else prompt[0]
        return embeddings[text].to(device or pipe._execution_device)

    pipe._get_t5_prompt_embeds = t5_embeddings
    return pipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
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
    encode(args.model, prompts, args.embeddings)
