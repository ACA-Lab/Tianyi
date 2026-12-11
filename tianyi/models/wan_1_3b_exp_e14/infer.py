"""Generate a video with the Wan 1.3B experiment's epoch-14 transformer."""

from pathlib import Path

import torch
from diffusers import WanPipeline, WanTransformer3DModel
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    torch.set_num_threads(4)
    base = Path(snapshot_download(**config["base"]))
    transformer = WanTransformer3DModel.from_single_file(
        hf_hub_download(**config["transformer"]),
        config=str(base / "transformer/config.json"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    return WanPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )


def main():
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )


if __name__ == "__main__":
    main()
