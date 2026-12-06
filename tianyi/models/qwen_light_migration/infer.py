"""Transfer the light and tone of a reference photograph with the Qwen ComfyUI graph."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, server_args=None, copy_input=False, restart_server=False):
    run_image_workflow(
        Path(__file__).parent,
        __doc__,
        image_node=("31", "7"),
        prompt_node="11",
        prompt_key="prompt",
        seed_field="seed",
        seed_nodes=("14",),
        save_node="78",
        server_args=server_args,
        copy_input=copy_input,
        restart_server=restart_server,
    )


if __name__ == "__main__":
    main()
