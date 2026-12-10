"""Generate images with ERNIE-Image Turbo Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/ernie_image_turbo_q4_k_m"
    run_text_workflow(
        model,
        "4",
        __doc__,
        prepare_adapter=prepare_gguf_server,
        prompt_key="value",
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
