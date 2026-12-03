"""Generate video and audio with Scrappy-Doo LTX-2.3 Pixar Toon."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("12",),
        save_node="21",
    )
