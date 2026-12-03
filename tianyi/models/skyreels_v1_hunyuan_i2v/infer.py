"""Generate image-conditioned videos with SkyReels V1 Hunyuan."""

from pathlib import Path

from tianyi.models.skyreels_v1 import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"), image_conditioned=True)
