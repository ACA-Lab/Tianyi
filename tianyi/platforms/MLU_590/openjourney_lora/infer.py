"""Generate images with Openjourney LoRA on MLU590."""

import json
from pathlib import Path

import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_pipeline as load_base
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/openjourney_lora"


def load_pipeline(config):
    base = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_base(base, device="cpu")
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        MODEL / "config.json",
        __doc__,
        sampling_overrides={"negative_prompt": None},
    )
