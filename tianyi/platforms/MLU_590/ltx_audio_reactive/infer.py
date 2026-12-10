"""Generate LTX 2.3 Audio Reactive clips on MLU590."""

from pathlib import Path

from tianyi.models.ltx_audio_reactive.infer import audio_prompt
from tianyi.platforms.MLU_590.comfy_ltx import run

MODEL = Path(__file__).resolve().parents[3] / "models/ltx_audio_reactive"


if __name__ == "__main__":
    run(
        MODEL,
        __doc__,
        image_node="30",
        format_prompt=audio_prompt,
        config_overrides={
            "server_args": [
                "--reserve-vram",
                "12",
                "--disable-cuda-malloc",
                "--cpu-vae",
                "--async-offload",
                "1",
            ],
            "custom_nodes": "/opt/tianyi/ltx-audio/nodes",
            "reference_audio": {
                "filename": "reference_beat.wav",
                "url": "https://raw.githubusercontent.com/ACA-Lab/Tianyi/a246d341effc586356506c8983c10e6401e2e3fd45e954c5d8a8aa6a5b2d7894/tianyi/models/ltx_audio_reactive/reference_beat.wav",
                "sha256": "79ec348fd47c1b482783925281893c50f59d5740cafb7eedd8a90d325ee2b971",
            },
        },
        node_overrides={"3": {"class_type": "LTXAudioReactiveLoRA"}},
        server_module="tianyi.platforms.MLU_590.ltx_audio_reactive.server",
    )
