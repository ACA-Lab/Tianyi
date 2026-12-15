"""Generate a video and soundtrack with JoyAI-Echo GGUF on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/joyai_echo_gguf"

if __name__ == "__main__":
    run_text_to_video(
        MODEL_DIR,
        "1",
        __doc__,
        prompt_key="prompt",
        seed_nodes=("1",),
        seed_field="seed",
        save_node="3",
        output_prefix="joyai-echo",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "ComfyUI_JoyAI_Echo_GGUF_Nodes",
        ),
    )
