"""Generate a video with audio using JoyAI-Echo Surgical on MetaX C500."""

import json

from tianyi.models.joyai_echo_surgical import infer

if __name__ == "__main__":
    infer.run_text_to_video(
        infer.HERE,
        "2",
        __doc__,
        load_workflow=infer.load_workflow,
        prompt_key="prompts",
        format_prompt=lambda prompt: json.dumps(
            {"prompts": [prompt]}, ensure_ascii=False
        ),
        seed_nodes=("3",),
        seed_field="seed",
        save_node="5",
        output_prefix="joyai-echo-surgical",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        ),
    )
