"""Edit a reference image with QuantStack FLUX.1 Kontext Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/quantstack_kontext_gguf"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="7",
        seed_nodes=("13",),
        seed_field="seed",
        save_node="15",
        prepare_adapter=prepare_gguf_server,
        copy_input=True,
    )
