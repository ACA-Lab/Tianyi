"""Generate video with the high- and low-noise AnimeGen Q6_K experts."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("10",),
        save_node="13",
        encode=partial(encode_webp, fps=16),
    )
