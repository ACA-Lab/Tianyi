"""Edit an image with joyfox's Qwen-Image-Edit-MeiTu model on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/joyfox_qwen_meitu"


def prepare_server(work, config):
    headless_server(work, config)
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work))


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="76",
        prompt_node="77",
        prompt_key="prompt",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="98",
        copy_input=True,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.joyfox_qwen_meitu.server",
    )
