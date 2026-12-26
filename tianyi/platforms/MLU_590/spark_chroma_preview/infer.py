"""Generate images with SPARK Chroma Preview on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(
        (
            "--base-directory",
            work,
            "--disable-async-offload",
            "--disable-triton-backend",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/spark_chroma_preview"
    run_text_workflow(
        model,
        "74",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("68",),
        seed_field="noise_seed",
        save_node="81",
        output_prefix="image",
    )
