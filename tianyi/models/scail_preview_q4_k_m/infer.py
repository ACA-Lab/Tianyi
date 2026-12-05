"""Generate a motion-driven video with SCAIL-Preview Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import image_requests
from tianyi.models.scail_video import generate

if __name__ == "__main__":
    generate(
        Path(__file__).resolve().parent, image_requests(__doc__, with_control=True)
    )
