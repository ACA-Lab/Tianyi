"""Run the LTX-2.3 style LoRAs with the shared ComfyUI graphs."""

from functools import partial
from pathlib import Path
from shutil import copyfile

from tianyi.models.comfy_video import COMFY, run_text_workflow
from tianyi.models.ltx_video import save_at_24fps
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config, *, setup):
    nodes = work / "custom_nodes" / "LTXVideo"
    nodes.mkdir(parents=True)
    for name in ("nodes_registry.py", "tiled_vae_decode.py"):
        (nodes / name).symlink_to(COMFY / "custom_nodes/LTXVideo" / name)
    copyfile(Path(__file__).with_name("ltx23_style_nodes.py"), nodes / "style.py")
    copyfile(setup, nodes / "__init__.py")

    headless_server(work, config)
    config["server_args"].extend(
        (
            "--base-directory",
            work,
            "--async-offload",
            "2",
            "--bf16-unet",
            "--disable-cuda-malloc",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
            "--fp16-text-enc",
        )
    )


def generate(
    model,
    description,
    *,
    encode=save_at_24fps,
    nodes=Path(__file__).with_name("ltx23_style_init.py"),
):
    run_text_workflow(
        model,
        "5",
        description,
        prepare_adapter=partial(prepare_server, setup=nodes),
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
        encode=encode,
    )
