"""Generate a 8-frame clip with Tune-A-Video Redshift Man Skiing."""

from pathlib import Path

from tianyi.models.tuneavideo_video import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
