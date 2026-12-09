"""Edit an RGB image with Ovedrive's Qwen-Image-Edit-2511 NF4 checkpoint."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.MLU_590.bnb_nf4 import load_qwen_image_edit

MODEL = Path(__file__).resolve().parents[3] / "models/ovedrive_qwen_edit_2511_nf4"


if __name__ == "__main__":
    run_cli(load_qwen_image_edit, edit_rgb, MODEL / "config.json", __doc__)
