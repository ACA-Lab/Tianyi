"""Edit an RGB reference with Qwen Image Edit Causal on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511.infer import edit
from tianyi.models.qwen_image_edit_causal.infer import load_pipeline

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "qwen_image_edit_causal"
    run_cli(
        partial(load_pipeline, device="mlu:0"), edit, model / "config.json", __doc__
    )
