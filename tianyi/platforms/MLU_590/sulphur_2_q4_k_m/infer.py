"""Generate video and audio with the aman5g Sulphur 2 quantization on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "sulphur_2_q4_k_m",
        "30",
        __doc__,
        prepare_gguf_server,
        seed_nodes=("2",),
        save_node="45",
        server_module="tianyi.platforms.MLU_590.abiray_sulphur_2_q4_k_m.server",
    )
