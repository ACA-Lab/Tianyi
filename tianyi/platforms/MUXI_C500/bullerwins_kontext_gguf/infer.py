"""Edit a reference image with Bullerwins FLUX.1 Kontext Q4_K_M on MetaX C500."""

from pathlib import Path

from tianyi.models.bullerwins_kontext_gguf import infer
from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        image_node="4",
        prompt_node="7",
        seed_nodes=("13",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        extra_server_args=(
            "--reserve-vram",
            "2",
            "--disable-cuda-malloc",
            "--async-offload",
            "1",
            "--disable-dynamic-vram",
            "--bf16-unet",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
