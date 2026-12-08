"""Run FFusion XL DreamShaper LoRA on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(4)
    checkpoint = hf_hub_download(**config["base"])
    base_config = download_files(**config["base_config"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe = StableDiffusionXLPipeline.from_single_file(
        checkpoint, config=base_config, torch_dtype=torch.float16, local_files_only=True
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="ffusion_selected"
    )
    pipe.set_adapters(["ffusion_selected"], adapter_weights=[config["adapter_scale"]])
    return pipe.to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
