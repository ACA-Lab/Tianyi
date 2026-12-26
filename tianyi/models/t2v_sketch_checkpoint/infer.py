"""Generate video with T2V Sketch Checkpoint 2500."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import TextToVideoSDPipeline, UNet3DConditionModel
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_truncated_video


def load_pipeline(config):
    source = Path(snapshot_download(**config["checkpoint"])) / "checkpoint-2500"
    unet = UNet3DConditionModel.from_pretrained(
        source / "unet", torch_dtype=torch.float16
    )
    index = json.loads((source / "model_index.json").read_text())
    index["unet"] = ["diffusers", "UNet3DConditionModel"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for component in ("scheduler", "text_encoder", "tokenizer", "unet", "vae"):
            (root / component).symlink_to(source / component)
        (root / "model_index.json").write_text(json.dumps(index))
        return TextToVideoSDPipeline.from_pretrained(
            root, unet=unet, torch_dtype=torch.float16, local_files_only=True
        )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_truncated_video,
    )
