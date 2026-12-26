"""Generate a four-frame Text2Video-Zero Arcane clip on MetaX C500."""

from pathlib import Path

from tianyi.models.text2video_zero import generate
from tianyi.models.text2video_zero_arcane import infer

if __name__ == "__main__":
    generate(Path(infer.__file__).with_name("config.json"), __doc__)
