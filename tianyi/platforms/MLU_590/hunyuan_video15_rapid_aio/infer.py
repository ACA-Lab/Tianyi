"""Sample 640p square clips with HunyuanVideo 1.5 Rapid AIO on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.hunyuan_video15_rapid_aio.infer import encode_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(
        (
            "--disable-cuda-malloc",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
        )
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "hunyuan_video15_rapid_aio",
        "3",
        __doc__,
        prepare_server,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        encode=encode_video,
        server_module=f"{__package__}.server",
    )
