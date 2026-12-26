"""Generate a video with Wan2.2 T2V A14B Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("10",),
        seed_field="noise_seed",
        save_node="14",
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
