"""Generate an eight-frame clip with VDO Hotshot-XL."""

from pathlib import Path

from tianyi.models.hotshot_video import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
