"""Generate images with the Z-Image Q4_K_S checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(*, extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "8",
        __doc__,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="18",
        output_prefix="image",
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
