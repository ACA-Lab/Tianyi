"""Animate a reference image with Remade Arc Shot."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def main():
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="9",
        prompt_node="5",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
    )


if __name__ == "__main__":
    main()
