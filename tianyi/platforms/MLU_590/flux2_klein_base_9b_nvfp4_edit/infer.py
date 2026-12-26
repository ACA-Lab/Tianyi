"""Edit an RGB reference with FLUX.2 Klein Base 9B NVFP4."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = (
    Path(__file__).resolve().parents[3] / "models" / "flux2_klein_base_9b_nvfp4_edit"
)


def prepare_server(work, config):
    config["server_args"].extend(
        (
            "--disable-all-custom-nodes",
            "--disable-cuda-malloc",
            "--reserve-vram",
            "2",
            "--async-offload",
            "1",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="76",
        prompt_node="74",
        seed_nodes=("73",),
        save_node="9",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.flux2_klein_base_9b_nvfp4_edit.server",
    )
