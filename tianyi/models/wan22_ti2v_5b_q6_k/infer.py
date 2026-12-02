"""Generate a text-conditioned video with Wan2.2 TI2V 5B Q6_K."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
    )
