"""Generate images with SPARK Chroma v1 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/spark_chroma_v1"
    run_text_workflow(
        model,
        "74",
        __doc__,
        prepare_adapter=prepare_native_server,
        server_module=f"{__package__}.server",
        seed_nodes=("68",),
        seed_field="noise_seed",
        save_node="81",
        output_prefix="image",
    )
