"""Generate a 65-frame clip with the LTX-2 DeepZoom LoRA on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx19_t2v import load_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_deepzoom"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        (
            "--bf16-unet",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
            "--fp16-text-enc",
        )
    )


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "5",
        __doc__,
        prepare_adapter=prepare_server,
        load_workflow=load_workflow,
        server_module="tianyi.platforms.MLU_590.ltx2_deepzoom.server",
    )
