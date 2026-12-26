"""Generate 128 × 128 pixel-art backgrounds on MetaX C500."""

from pathlib import Path

from tianyi.models.pixel_art_jrpg_background import infer as reference

if __name__ == "__main__":
    reference.run_cli(Path(reference.__file__).with_name("config.json"))
