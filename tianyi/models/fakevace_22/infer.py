"""Generate a text-conditioned video with FakeVace2.2."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "2",
        __doc__,
        seed_nodes=("11",),
        seed_field="noise_seed",
        save_node="16",
    )
