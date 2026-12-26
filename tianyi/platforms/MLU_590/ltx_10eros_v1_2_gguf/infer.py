"""Generate LTX 2.3 10Eros v1.2 GGUF video on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    config["server_args"].extend(("--base-directory", "/opt/tianyi/ltx-gguf"))
    headless_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "ltx_10eros_v1_2_gguf",
        __doc__,
        image_node="7",
        prompt_node="4",
        prepare_adapter=prepare_server,
    )
