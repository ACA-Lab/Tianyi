"""Transfer the light and tone of a reference photograph with the Qwen ComfyUI graph."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).parent,
        __doc__,
        image_node=("31", "7"),
        prompt_node="11",
        prompt_key="prompt",
        seed_field="seed",
        seed_nodes=("14",),
        save_node="78",
    )
