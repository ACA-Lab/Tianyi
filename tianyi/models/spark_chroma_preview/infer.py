"""Generate images with SPARK Chroma Preview."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "74",
        __doc__,
        seed_nodes=("68",),
        seed_field="noise_seed",
        save_node="81",
        output_prefix="image",
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
