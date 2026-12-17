"""Animate a reference image with Remade Crush on MLU590."""

from pathlib import Path

from tianyi.models.remade_wan_i2v import run_adapter
from tianyi.platforms.MLU_590.comfy_wan_camera import MODELS, prepare_server


def prepare_crush(work, config):
    prepare_server(work, config)
    nodes = work / "custom_nodes" / "crush"
    nodes.mkdir(parents=True)
    (nodes / "__init__.py").symlink_to(Path(__file__).with_name("cache.py"))
    config["server_args"].extend(
        ("--base-directory", work, "--whitelist-custom-nodes", "crush")
    )


if __name__ == "__main__":
    run_adapter(MODELS / "remade_crush", __doc__, prepare_adapter=prepare_crush)
