"""Animate a reference portrait with LTX 2.3 Character Storyboard on MLU590."""

from pathlib import Path
from shutil import copyfile

from tianyi.models.comfy_video import COMFY, run_image_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    nodes = work / "custom_nodes" / "storyboard"
    nodes.mkdir()
    for module in (
        "iclora",
        "iclora_attention",
        "latents",
        "nodes_registry",
        "tiled_fusion_plan",
    ):
        name = f"{module}.py"
        (nodes / name).symlink_to(COMFY / "custom_nodes/LTXVideo" / name)
    copyfile(Path(__file__).with_name("guide.py"), nodes / "__init__.py")
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_to_video(
        models / "ltx23_character_storyboard",
        __doc__,
        image_node="24",
        prompt_node="5",
        center_crop=(768, 512),
        prepare_adapter=prepare_server,
        server_module=f"{__package__}.server",
    )
