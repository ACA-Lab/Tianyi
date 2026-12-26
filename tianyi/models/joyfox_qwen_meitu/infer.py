"""Edit an RGB image with joyfox's Qwen-Image-Edit-MeiTu checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="76",
        prompt_node="77",
        prompt_key="prompt",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="98",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
