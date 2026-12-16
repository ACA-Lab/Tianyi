"""Edit a reference photo with HiDream O1 Image on MetaX C500."""

from pathlib import Path

from tianyi.models.hidream_o1 import run

CONFIG = Path(__file__).resolve().parents[3] / "models/hidream_o1_image/config.json"

if __name__ == "__main__":
    # The native sampler rounds the requested 512 × 512 canvas up to 2048 × 2048.
    run(CONFIG, __doc__, editing=True, resize_output=True)
