"""Generate video from a reference image with Remade Puppy."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def add_trigger(prompt):
    return f"{prompt} pu11y puppy effect"


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="9",
        prompt_node="5",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        format_prompt=add_trigger,
    )
