"""Generate images with QuantFunc Nunchaku Qwen-Image-2512 INT4 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.nunchaku_qwen_t2i import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/quantfunc_nunchaku_qwen_image_2512/config.json"
)

if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
