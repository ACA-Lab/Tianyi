"""Generate video and audio with the quantized JoyAI-Echo pipeline on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/joyai_echo_gguf"


def prepare(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        [
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
        ]
    )


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "1",
        __doc__,
        prepare_adapter=prepare,
        prompt_key="prompt",
        seed_nodes=("1",),
        seed_field="seed",
        save_node="3",
        output_prefix="joyai-echo",
        server_module="tianyi.platforms.MLU_590.joyai_echo_gguf.server",
    )
