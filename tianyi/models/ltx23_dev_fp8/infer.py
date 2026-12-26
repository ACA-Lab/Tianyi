"""Generate a video with LTX-2.3 Dev FP8."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(*, extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("12",),
        save_node="21",
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
