"""Generate an image with the Diroverflo FLUX.2 Klein 9B LoRA on MLU590."""

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/diroverflo_flux_klein_9b/config.json"
)


def load_pipeline(config):
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers import Flux2KleinPipeline

    set_precision()
    pipe = Flux2KleinPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="target_lora"
    )
    pipe.set_adapters("target_lora", adapter_weights=[1.0])
    pipe.text_encoder.to(torch.float16)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
