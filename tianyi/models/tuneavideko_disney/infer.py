"""Generate a 14-frame clip with Tune-A-VideKO Disney."""

from pathlib import Path

from tianyi.models.tuneavideo_video import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
