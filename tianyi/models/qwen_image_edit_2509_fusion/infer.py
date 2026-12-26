"""Edit an RGB image with dx8152's Qwen-Image-Edit-2509-Fusion checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="31",
        prompt_node="11",
        prompt_key="prompt",
        seed_nodes=("14",),
        seed_field="seed",
        save_node="46",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
