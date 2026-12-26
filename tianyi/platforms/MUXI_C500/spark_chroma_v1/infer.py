"""Generate SPARK Chroma V1 images on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.spark_chroma_v1 import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "74",
        __doc__,
        seed_nodes=("68",),
        seed_field="noise_seed",
        save_node="81",
        output_prefix="image",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
