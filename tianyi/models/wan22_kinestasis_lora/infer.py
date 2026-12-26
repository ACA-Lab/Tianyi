"""Generate clips with the Wan2.2 Kinestasis high-noise adapter."""

from pathlib import Path

import torch
from diffusers import UniPCMultistepScheduler, WanPipeline
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config, *, threads=4):
    torch.set_num_threads(threads)
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = WanPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=4.0
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="banostasis_high"
    )
    pipe.transformer.set_adapters("banostasis_high", 0.9)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
