"""Generate videos with the four-step Bernini-R LightX2V adapters."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "9",
        __doc__,
        seed_nodes=("15",),
        save_node="19",
    )
