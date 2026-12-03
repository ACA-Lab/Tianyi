"""Generate images with Chroma Unlocked v50 Q8_0."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "74",
        __doc__,
        seed_nodes=("68",),
        seed_field="noise_seed",
        save_node="81",
        output_prefix="image",
    )
