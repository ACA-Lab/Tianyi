"""Generate a 8-frame clip with Tune-A-Video Bear Guitar."""

from pathlib import Path

from tianyi.models.tuneavideo_video import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
