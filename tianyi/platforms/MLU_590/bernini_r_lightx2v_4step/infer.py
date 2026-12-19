"""Generate a video with the four-step Bernini-R LightX2V LoRAs on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/bernini_r_lightx2v_4step",
        "9",
        __doc__,
        prepare_adapter=prepare_native_server,
        seed_nodes=("15",),
        save_node="19",
        server_module=f"{__package__}.server",
    )
