"""Extend a photo with Krea 2 Turbo and the outpaint LoRA on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora
import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from pipeline import Krea2Transformer2DModel

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_outpaint import infer


def load_pipeline(config):
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    # Load the author's transformer before Diffusers resolves the pipeline components.
    transformer = Krea2Transformer2DModel.from_pretrained(
        str(Path(base) / "transformer"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe = DiffusionPipeline.from_pretrained(
        base,
        custom_pipeline="/opt/tianyi/krea2-edit/outpaint",
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    weight = Path(hf_hub_download(**config["adapter"]))
    name = config["adapter_name"]
    pipe.load_lora_weights(
        str(weight.parent), weight_name=weight.name, adapter_name=name
    )
    pipe.set_adapters([name], weights=[1.0])
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
