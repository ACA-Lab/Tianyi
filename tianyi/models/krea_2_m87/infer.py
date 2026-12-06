"""Generate an image with the M87 adapter on Krea 2 Turbo."""

from pathlib import Path

import torch
from diffsynth.pipelines.krea2 import Krea2Pipeline, ModelConfig
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    encoder = download_files(**config["encoder"])
    shards = [
        str(encoder / name)
        for name in config["encoder"]["files"]
        if name.endswith(".safetensors")
    ]
    pipeline = Krea2Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(path=hf_hub_download(**config["base"])),
            ModelConfig(path=shards),
            ModelConfig(path=hf_hub_download(**config["vae"])),
        ],
        tokenizer_config=ModelConfig(path=str(encoder)),
        vram_limit=30,
    )
    pipeline.load_lora(pipeline.dit, hf_hub_download(**config["adapter"]), alpha=0.8)
    return pipeline


@torch.inference_mode()
def generate(pipeline, prompt, *, seed, **sampling):
    return pipeline(prompt=prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
