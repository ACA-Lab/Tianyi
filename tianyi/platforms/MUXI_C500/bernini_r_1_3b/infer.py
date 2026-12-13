"""Generate a video with the native Bernini-R 1.3B guider on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.bernini_r_1_3b import infer
from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        save_node="13",
        encode=partial(encode_webp, fps=16),
        extra_server_args=("--disable-dynamic-vram", "--disable-triton-backend"),
    )
