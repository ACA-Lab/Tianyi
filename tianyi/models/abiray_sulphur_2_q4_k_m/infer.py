"""Generate Sulphur 2 video and audio with the archived two-stage sampler."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "30",
        __doc__,
        seed_nodes=("2",),
        save_node="45",
    )
