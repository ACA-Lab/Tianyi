"""Generate video and audio with Sulphur 2 Base on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "sulphur_2_base",
        "30",
        __doc__,
        prepare_native_server,
        seed_nodes=("2",),
        save_node="45",
        server_module=f"{__package__}.server",
    )
