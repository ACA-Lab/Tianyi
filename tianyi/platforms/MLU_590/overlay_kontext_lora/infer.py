"""Edit one RGB image with Overlay Kontext on MLU590."""

import sys
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import edit_with_philox, load_for_philox

if __name__ == "__main__":
    sys.modules["mistral_common"] = None
    config = (
        Path(__file__).resolve().parents[3] / "models/overlay_kontext_lora/config.json"
    )
    run_cli(load_for_philox, edit_with_philox, config, __doc__)
