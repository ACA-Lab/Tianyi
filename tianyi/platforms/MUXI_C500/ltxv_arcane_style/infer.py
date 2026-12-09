"""Generate an Arcane-styled video with LTX-Video on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.models.ltxv_arcane_style import infer

if __name__ == "__main__":
    run_text_to_video(
        Path(infer.__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("9",),
        extra_server_args=("--disable-dynamic-vram", "--disable-all-custom-nodes"),
    )
