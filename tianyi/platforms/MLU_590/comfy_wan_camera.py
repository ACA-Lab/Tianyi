"""Run Wan camera-motion LoRAs with their published ComfyUI graph."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.png_video import encode_frames
from tianyi.models.remade_wan_i2v import run_adapter
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODELS = Path(__file__).resolve().parents[2] / "models"


def prepare_server(work, config, *, low_vram=False, server_args=None):
    if server_args is not None:
        config["server_args"] = list(server_args)
    elif low_vram or os.environ.get("TIANYI_MLU_WAN_CAMERA_LOW_VRAM") == "1":
        config["server_args"] = [
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "12",
        ]
    config["server_args"].append("--disable-all-custom-nodes")
    headless_server(work, config)


def run(model, description, *, format_prompt=str, server_args=None):
    run_image_to_video(
        MODELS / model,
        description,
        image_node="9",
        prompt_node="5",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        prepare_adapter=partial(prepare_server, server_args=server_args),
        format_prompt=format_prompt,
    )


def run_frame_export(model, description, *, preset=None):
    run_adapter(
        MODELS / model,
        description,
        prepare_adapter=partial(prepare_server, low_vram=True),
        encode=partial(encode_frames, preset=preset),
    )


def run_cached(model, description, *, cache_gib):
    def prepare(work, config):
        prepare_server(work, config)
        nodes = work / "custom_nodes" / "wan_cache"
        nodes.mkdir(parents=True)
        (nodes / "__init__.py").symlink_to(
            Path(__file__).with_name("comfy_wan_cache.py")
        )
        os.environ["TIANYI_MLU_WAN_CACHE_GIB"] = str(cache_gib)
        config["server_args"].extend(
            ("--base-directory", work, "--whitelist-custom-nodes", "wan_cache")
        )

    run_adapter(MODELS / model, description, prepare_adapter=prepare)
