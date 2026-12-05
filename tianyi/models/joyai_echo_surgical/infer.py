"""Generate video and audio with the JoyAI-Echo LTX 2.3 Surgical workflow."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.comfy_video import run_text_to_video
from tianyi.models.modelscope_files import download_files

HERE = Path(__file__).resolve().parent


def load_workflow(config):
    graph = json.loads((HERE / "workflow.json").read_text())
    loader = graph["1"]["inputs"]
    loader["checkpoint_path"] = hf_hub_download(**config["checkpoint"])
    gemma = json.loads((HERE.parent / "joyai_echo_gemma.json").read_text())
    loader["gemma_path"] = str(download_files(**gemma))
    return config, graph


if __name__ == "__main__":
    run_text_to_video(
        HERE,
        "2",
        __doc__,
        load_workflow=load_workflow,
        prompt_key="prompts",
        format_prompt=lambda prompt: json.dumps(
            {"prompts": [prompt]}, ensure_ascii=False
        ),
        seed_nodes=("3",),
        seed_field="seed",
        save_node="5",
        output_prefix="joyai-echo-surgical",
    )
