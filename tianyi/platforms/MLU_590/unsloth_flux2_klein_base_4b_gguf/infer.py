"""Edit a reference image with Unsloth FLUX.2 Klein Base 4B Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/unsloth_flux2_klein_base_4b_gguf"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="76",
        prompt_node="74",
        prompt_key="text",
        seed_nodes=("73",),
        seed_field="noise_seed",
        save_node="9",
        prepare_adapter=prepare_gguf_server,
        copy_input=True,
    )
