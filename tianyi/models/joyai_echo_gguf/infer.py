"""Generate a video and soundtrack with the JoyAI-Echo GGUF workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

if __name__ == "__main__":
    run_text_to_video(
        Path(__file__).resolve().parent,
        "1",
        __doc__,
        prompt_key="prompt",
        seed_nodes=("1",),
        seed_field="seed",
        save_node="3",
        output_prefix="joyai-echo",
    )
