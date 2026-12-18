"""Generate with the four-step PCM adapter for Stable Diffusion XL."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(4)
    source = snapshot_download(**config["base"])
    pipe = StableDiffusionXLPipeline.from_pretrained(
        source, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
        clip_sample=False,
        set_alpha_to_one=False,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="pcm4"
    )
    pipe.set_adapters(["pcm4"], adapter_weights=[1.0])
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
