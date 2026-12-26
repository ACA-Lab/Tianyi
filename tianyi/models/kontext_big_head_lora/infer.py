"""Edit a reference image with Kontext Big Head LoRA through ComfyUI."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, extra_server_args=()):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="5",
        prompt_node="8",
        seed_nodes=("14",),
        seed_field="seed",
        save_node="16",
        copy_input=True,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
