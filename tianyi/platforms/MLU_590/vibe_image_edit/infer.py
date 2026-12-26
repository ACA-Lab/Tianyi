"""Edit a source image with VIBE on MLU590."""

import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    from vibe.editor import ImageEditor

    return ImageEditor(
        checkpoint_path=snapshot_download(**config["snapshot"]),
        device="mlu:0",
        **config["sampling"],
    )


if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    torch.backends.mlu.matmul.allow_tf32 = False
    from tianyi.models.vibe_image_edit.infer import edit

    config = Path(__file__).resolve().parents[3] / "models/vibe_image_edit/config.json"
    run_cli(load_pipeline, edit, config, __doc__)
