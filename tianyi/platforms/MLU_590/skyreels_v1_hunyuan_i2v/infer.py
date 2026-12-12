"""Run SkyReels V1 image-to-video on two MLU590 cards."""

import sys
from pathlib import Path

# Spawned ranks import this file before loading the SkyReels pipeline.
if __name__ in ("__main__", "__mp_main__"):
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None

if __name__ == "__main__":
    from tianyi.models.skyreels_v1 import generate

    config = Path(__file__).parents[3] / "models/skyreels_v1_hunyuan_i2v/config.json"
    generate(config, image_conditioned=True)
