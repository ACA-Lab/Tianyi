"""Edit an RGB image with unsloth's Qwen-Image-Edit-2509-GGUF checkpoint."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        copy_input=True,
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
    )
