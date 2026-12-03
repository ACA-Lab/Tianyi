"""Generate video with Bernini-R's text-conditioned native guider."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        save_node="13",
        encode=partial(encode_webp, fps=16),
    )
