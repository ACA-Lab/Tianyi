"""Edit an RGB image with black-forest-labs's FLUX.2-dev-NVFP4 checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="140",
        prompt_node="123",
        prompt_key="text",
        seed_nodes=("125",),
        seed_field="noise_seed",
        save_node="9",
        copy_input=True,
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
