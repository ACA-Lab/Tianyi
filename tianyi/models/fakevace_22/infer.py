"""Generate a text-conditioned video with FakeVace2.2."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(server_args=None):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "2",
        __doc__,
        seed_nodes=("11",),
        seed_field="noise_seed",
        save_node="16",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
