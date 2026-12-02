"""Generate a four-frame Text2Video-Zero Avatar clip."""

from pathlib import Path

from tianyi.models.text2video_zero import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"), __doc__)
