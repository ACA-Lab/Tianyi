"""Generate a Tune-A-Video Redshift Man Skiing clip on MLU590."""

import sys
from pathlib import Path

import huggingface_hub

from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/tuneavideo_redshift_man_skiing/config.json"
)

if __name__ == "__main__":
    for backend in ("xformers", "transformer_engine", "mistral_common"):
        sys.modules[backend] = None

    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download

    from tianyi.models.tuneavideo_video import generate

    set_precision()
    generate(CONFIG, device="mlu:0")
