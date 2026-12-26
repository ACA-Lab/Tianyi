"""Edit one RGB image with FireRed Image Edit 1.1 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.firered_image_edit_1_1.infer import load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511.infer import edit

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/firered_image_edit_1_1/config.json"
)

if __name__ == "__main__":
    torch.set_num_threads(5)
    run_cli(load_pipeline, edit, CONFIG, __doc__)
