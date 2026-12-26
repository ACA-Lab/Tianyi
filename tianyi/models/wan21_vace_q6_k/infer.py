"""Generate a video with Wan2.1 VACE 14B Q6_K."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(server_args=None):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="114",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
