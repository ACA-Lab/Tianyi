"""Load Qwen vision-language models for image captioning on MLU590."""

from functools import partial
from pathlib import Path

import torch
from transformers import AutoProcessor

from tianyi.models.captioning import run_cli
from tianyi.models.qwen_caption import make_captioner
from tianyi.platforms.MLU_590.precision import set_precision

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_captioner(model_type, config, *, strict):
    set_precision()
    repo = config["repo_id"]
    revision = config["revision"]
    options = {**config["model_kwargs"], "device_map": {"": "cpu"}}
    model, loading_info = model_type.from_pretrained(
        repo,
        revision=revision,
        torch_dtype=getattr(torch, config["dtype"]),
        output_loading_info=True,
        low_cpu_mem_usage=True,
        **options,
    )
    if strict:
        failures = {key: value for key, value in loading_info.items() if value}
        if failures:
            raise RuntimeError(f"Qwen checkpoint mismatch: {failures}")
    model.to("mlu:0").eval()
    processor = AutoProcessor.from_pretrained(repo, revision=revision, use_fast=False)
    return make_captioner(
        model, processor, device="mlu:0", clean_up_tokenization_spaces=False
    )


def run(model, model_type, description, *, strict=False):
    run_cli(
        partial(load_captioner, model_type, strict=strict),
        MODELS / model / "config.json",
        description,
        seed_device=torch.mlu.manual_seed_all,
    )
