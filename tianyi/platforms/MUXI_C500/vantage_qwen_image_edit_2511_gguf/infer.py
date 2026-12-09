"""Edit an image with vantagewithai Qwen-Image-Edit-2511 GGUF on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.vantage_qwen_image_edit_2511_gguf import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
        server_args=[
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ],
    )
