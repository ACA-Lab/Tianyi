"""Run the JoyAI Image Edit Plus ComfyUI workflow on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL = Path(__file__).parents[3] / "models/joyai_image_edit_plus_comfyui"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="41",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="9",
        copy_input=True,
        server_args=(
            "--reserve-vram",
            "3",
            "--disable-cuda-malloc",
            "--disable-async-offload",
            "--disable-all-custom-nodes",
            "--database-url",
            "sqlite:////tmp/tianyi-joyai.db",
        ),
    )
