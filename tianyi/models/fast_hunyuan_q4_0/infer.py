"""Generate videos with the FastHunyuan Q4_0 ComfyUI workflow."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp_h264

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(encode_webp_h264, fps=24, preset="veryfast", crf=15),
    )
