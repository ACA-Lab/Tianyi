"""Edit a reference image with FLUX.2 Klein 9B FP8 in ComfyUI."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="76",
        prompt_node="74",
        seed_nodes=("73",),
        seed_field="noise_seed",
        save_node="9",
        copy_input=True,
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
