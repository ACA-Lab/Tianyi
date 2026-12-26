"""Edit a reference image with QuantStack FLUX.1 Kontext Q4_K_M on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.quantstack_kontext_gguf import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="7",
        seed_nodes=("13",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        server_args=[
            "--reserve-vram",
            "4",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ],
    )
