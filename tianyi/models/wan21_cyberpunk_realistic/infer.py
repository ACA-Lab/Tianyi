"""Generate a clip with the Wan Cyberpunk Realistic adapter."""

from pathlib import Path

from tianyi.models.comfy_video import encode_ffv1, run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        copy_input=True,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=encode_ffv1,
    )
