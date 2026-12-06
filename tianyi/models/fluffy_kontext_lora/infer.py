"""Edit a reference image with Fluffy Kontext LoRA through ComfyUI."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="133",
        prompt_node="181",
        seed_nodes=("178",),
        seed_field="seed",
        save_node="180",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
