"""Animate a reference image with Remade Electrify."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def main(*, extra_server_args=()):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="9",
        prompt_node="5",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
