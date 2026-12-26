"""Edit an RGB image with nhathoangfoto's Flux.2-Klein-9B-Mannequin checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="76",
        prompt_node="75:74",
        prompt_key="text",
        seed_nodes=("75:73",),
        seed_field="noise_seed",
        save_node="9",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
