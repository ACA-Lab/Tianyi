"""Generate images with the Zeta-Chroma Base DINO Distance checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(*, extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
