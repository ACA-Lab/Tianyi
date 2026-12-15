"""Edit an RGB image with Ovedrive Qwen Image Edit 2511 NF4 on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.MUXI_C500.ovedrive_qwen_edit_2509_nf4.model import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/ovedrive_qwen_edit_2511_nf4/config.json"
)

if __name__ == "__main__":
    run_cli(load_pipeline, edit_rgb, CONFIG, __doc__)
