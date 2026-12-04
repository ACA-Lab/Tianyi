"""Generate video with the LTX-2.3 distilled INT4 CUDA checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("12",),
        save_node="21",
    )
