"""Generate a JoyAI-Echo Surgical clip and soundtrack on MLU590."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/joyai_echo_surgical"


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    loader = graph["1"]["inputs"]
    loader["checkpoint_path"] = hf_hub_download(**config["checkpoint"])
    gemma = json.loads((MODEL.parent / "joyai_echo_gemma.json").read_text())
    loader["gemma_path"] = str(download_files(**gemma))
    return config, graph


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "2",
        __doc__,
        prepare_adapter=headless_server,
        load_workflow=load_workflow,
        prompt_key="prompts",
        format_prompt=lambda prompt: json.dumps(
            {"prompts": [prompt]}, ensure_ascii=False
        ),
        seed_nodes=("3",),
        seed_field="seed",
        save_node="5",
        output_prefix="joyai-echo-surgical",
        server_module="tianyi.platforms.MLU_590.ltx23_transition_lora.server",
    )
