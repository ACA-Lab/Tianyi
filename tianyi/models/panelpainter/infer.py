"""Edit an RGB image with the PanelPainter V3 Qwen 2511 workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="131",
        prompt_node="7",
        prompt_key="positive_prompt",
        seed_nodes=("7",),
        seed_field="seed",
        save_node="36",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
