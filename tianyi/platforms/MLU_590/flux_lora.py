"""Run FLUX.1-dev LoRAs with the MLU590 precision settings."""

from functools import partial, wraps
from pathlib import Path

import torch

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux import configure

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_model(config):
    options = {**config, "upcast_vae": True}
    return configure(load_pipeline(options, device="mlu:0", fuse=True))


def run(model, description):
    run_cli(load_model, MODELS / model / "config.json", description)


def load_fp32_t5(config):
    pipe = load_pipeline(config, device="mlu:0", text_encoder_2_dtype=torch.float32)
    encode_prompt = pipe.encode_prompt

    @wraps(encode_prompt)
    def encode(*args, **kwargs):
        embeddings = encode_prompt(*args, **kwargs)
        return tuple(
            value.to(pipe.transformer.dtype)
            if torch.is_tensor(value) and value.is_floating_point()
            else value
            for value in embeddings
        )

    pipe.encode_prompt = encode
    return pipe


def run_unfused(model, description, *, fp32_t5=False):
    run_cli(
        load_fp32_t5 if fp32_t5 else partial(load_pipeline, device="mlu:0"),
        MODELS / model / "config.json",
        description,
        sampling_overrides={
            "generator_device": "cpu",
            "width": 1024,
            "height": 1024,
            "num_inference_steps": 28,
            "max_sequence_length": 512,
        },
    )
