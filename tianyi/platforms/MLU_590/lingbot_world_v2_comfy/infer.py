"""Animate a still with the four-step LingBot World V2 workflow on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.lingbot_world_v2_comfy.infer import bind_sampler_prompt
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/lingbot_world_v2_comfy"
NODES = Path("/opt/tianyi/lingbot-world-comfy/ComfyUI_Rebels_LingBotWorld")


def prepare_server(work, config):
    prepare_gguf_server(work, config)
    (work / "custom_nodes" / NODES.name).symlink_to(NODES, target_is_directory=True)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="2",
        seed_nodes=("7",),
        seed_field="seed",
        save_node="8",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.lingbot_world_v2_comfy.server",
        configure_input=bind_sampler_prompt,
        encode=partial(encode_webp, fps=16),
    )
