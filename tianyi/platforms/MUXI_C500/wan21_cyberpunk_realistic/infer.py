"""Animate a reference image with Wan2.1 Cyberpunk Realistic on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import encode_ffv1, run_image_workflow
from tianyi.models.wan21_cyberpunk_realistic import infer as reference

if __name__ == "__main__":
    run_image_workflow(
        Path(reference.__file__).parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        copy_input=True,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=encode_ffv1,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
