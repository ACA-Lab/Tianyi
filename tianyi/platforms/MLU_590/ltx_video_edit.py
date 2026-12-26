"""Load the LTX video guide and tiled decoder for paired DAVIS edits."""

from pathlib import Path
from shutil import copyfile

from tianyi.models.comfy_video import COMFY, comfy_server


def edit_server(work, args):
    nodes = work / "custom_nodes/LTXVideo"
    nodes.mkdir(parents=True)
    for module in (
        "iclora",
        "iclora_attention",
        "latents",
        "nodes_registry",
        "tiled_fusion_plan",
        "tiled_vae_decode",
    ):
        name = f"{module}.py"
        (nodes / name).symlink_to(COMFY / "custom_nodes/LTXVideo" / name)
    copyfile(Path(__file__).with_name("ltx_edit_nodes.py"), nodes / "__init__.py")
    frontend = work / "web"
    frontend.mkdir()
    args.extend(
        (
            "--base-directory",
            work,
            "--front-end-root",
            frontend,
            "--disable-cuda-malloc",
            "--async-offload",
            "2",
        )
    )
    return comfy_server(
        work, args, server_module="tianyi.platforms.MLU_590.ltx23_style_server"
    )
