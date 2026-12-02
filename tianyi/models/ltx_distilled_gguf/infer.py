"""Generate LTX 2.3 video with the distilled Q6_K GGUF transformer."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

if __name__ == "__main__":
    run_text_to_video(Path(__file__).resolve().parent, "4", __doc__)
