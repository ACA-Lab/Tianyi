"""Generate film-style photographs with the CineStill LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_philox import generate
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/flux_cinestill/config.json"


def load_pipeline(config):
    prepare_runtime()

    import peft.tuners.lora.model as lora_model
    import torch
    from diffusers import FluxPipeline
    from huggingface_hub import hf_hub_download

    from tianyi.models.modelscope_files import download_files

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    base = download_files(**config["base"])
    pipe = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device="mlu")
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
