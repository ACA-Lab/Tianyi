"""Generate a video with Wan2.1 T2V 1.3B Q4_0."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video


def main(*, load_workflow=None):
    run_text_to_video(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="11",
        load_workflow=load_workflow,
    )


if __name__ == "__main__":
    main()
