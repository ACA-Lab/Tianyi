"""Generate a video with Wan2.2 I2V A14B Q6_K."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def main(extra_server_args=()):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="5",
        seed_nodes=("10",),
        seed_field="noise_seed",
        save_node="14",
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
