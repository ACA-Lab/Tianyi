"""Generate a video with Calcuis Fast HunyuanVideo Q4_0."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "44",
        __doc__,
        seed_nodes=("25",),
        seed_field="noise_seed",
        save_node="75",
        encode=partial(encode_webp, fps=24),
    )
