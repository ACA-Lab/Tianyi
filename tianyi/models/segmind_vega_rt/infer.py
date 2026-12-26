"""Run Segmind VegaRT on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import AutoPipelineForText2Image, LCMScheduler
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0", *, add_watermarker=None):
    base = snapshot_download(**config["base"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe = AutoPipelineForText2Image.from_pretrained(
        base,
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
        add_watermarker=add_watermarker,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora()
    return pipe.to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
