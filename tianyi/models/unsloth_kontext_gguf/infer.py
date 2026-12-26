"""Edit a reference image with Unsloth FLUX.1 Kontext Q4_K_M in ComfyUI."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="7",
        seed_nodes=("13",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
