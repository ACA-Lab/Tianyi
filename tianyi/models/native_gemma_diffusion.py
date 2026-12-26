"""Condition the native image samplers on Gemma and keep their JPEG output semantics."""

import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_gemma(checkpoint, negative_prompt, max_length, *, device="cuda"):
    path = snapshot_download(**checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "right"
    encoder = (
        AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
        .get_decoder()
        .to(device)
    )
    tokens = tokenizer(
        negative_prompt,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).to(device)
    return tokenizer, encoder, encoder(tokens.input_ids, tokens.attention_mask)[0]


def write_requests(source, config, model, requests, *sampler_args):
    source.dict_prompt = True
    with tempfile.TemporaryDirectory() as output_dir:
        source.save_root = output_dir
        for index, request in enumerate(requests):
            key = str(index)
            config.seed = request["seed"]
            source.data_dict = {key: {"prompt": request["prompt"]}}
            source.visualize(
                config,
                config,
                model,
                [key],
                1,
                config.step,
                config.cfg_scale,
                *sampler_args,
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            jpeg = Path(output_dir) / f"{key}.jpg"
            with Image.open(jpeg) as image:
                image.convert("RGB").save(output)
            jpeg.unlink()
