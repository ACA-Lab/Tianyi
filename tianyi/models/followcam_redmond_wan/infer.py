"""Generate video with the FollowCam Redmond high- and low-noise adapters."""

from pathlib import Path

import torch
from diffusers import WanPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = WanPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    for name, transformer in (("high", pipe.transformer), ("low", pipe.transformer_2)):
        weight = Path(hf_hub_download(**config["adapters"][name]))
        adapter_name = f"followcam_{name}"
        pipe.load_lora_weights(
            str(weight.parent),
            weight_name=weight.name,
            adapter_name=adapter_name,
            load_into_transformer_2=name == "low",
        )
        transformer.set_adapters(adapter_name, config["adapter_scale"])
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
