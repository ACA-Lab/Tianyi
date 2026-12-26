"""Generate video with LTX 2.3 Fantasy Realism."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.models.ltx_video import save_at_24fps

if __name__ == "__main__":
    run_text_to_video(
        Path(__file__).resolve().parent, "5", __doc__, encode=save_at_24fps
    )
