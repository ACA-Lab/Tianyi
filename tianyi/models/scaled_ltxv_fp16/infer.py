"""Generate videos with the Scaled LTXV FP16 ComfyUI workflow."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp_h264

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("72",),
        seed_field="noise_seed",
        save_node="41",
        encode=partial(encode_webp_h264, fps=24, preset="veryfast", faststart=True),
    )
