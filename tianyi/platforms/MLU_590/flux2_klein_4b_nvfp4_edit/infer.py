"""Edit an RGB reference with the FLUX.2 Klein 4B NVFP4 workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "flux2_klein_4b_nvfp4_edit"


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="56",
        prompt_node="6",
        seed_nodes=("25",),
        save_node="9",
        copy_input=True,
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.flux2_klein_4b_nvfp4_edit.server",
    )
