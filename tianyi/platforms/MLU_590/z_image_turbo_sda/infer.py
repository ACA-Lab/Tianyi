"""Generate images with Z-Image-Turbo SDA on MLU590."""

from hashlib import file_digest
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.lokr import merge_lokr
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.z_image_rope import install

CONFIG = Path(__file__).resolve().parents[3] / "models/z_image_turbo_sda/config.json"
ADAPTER_SHA256 = "17c6fc1b1781ddd2700d0ad0f458ab3bec1361bf134785d42988eb36c3cbcc44"


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    with adapter.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ADAPTER_SHA256:
            raise ValueError(f"Unexpected SDA adapter SHA-256 for {adapter}")

    pipeline = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    merge_lokr(pipeline.transformer, adapter)
    return pipeline.to("mlu:0")


if __name__ == "__main__":
    install(angles_on_device=True)
    run_cli(load_pipeline, CONFIG, __doc__)
