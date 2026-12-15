"""Edit a source image with the mixed NVFP4 FLUX.2-dev model on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "flux2_dev_nvfp4_edit"


def prepare_server(work, config):
    config["server_args"].extend(
        ("--reserve-vram", "3", "--disable-cuda-malloc", "--async-offload", "1")
    )
    prepare_native_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="140",
        prompt_node="123",
        seed_nodes=("125",),
        save_node="9",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.flux2_dev_nvfp4_edit.server",
    )
