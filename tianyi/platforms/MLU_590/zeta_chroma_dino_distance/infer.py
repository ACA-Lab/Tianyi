"""Generate images with Zeta-Chroma Base DINO Distance on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work, "--disable-triton-backend"))
    headless_server(work, config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/zeta_chroma_dino_distance"
    run_text_workflow(
        model,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
