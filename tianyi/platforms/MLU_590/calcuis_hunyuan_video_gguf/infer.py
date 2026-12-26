"""Generate HunyuanVideo Q6_K clips from the A100 ComfyUI workflow."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.hunyuan_video_i2v_q4_1.infer import prepare


def prepare_server(work, config):
    prepare(work, config)
    config["server_args"].append("--use-pytorch-cross-attention")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "calcuis_hunyuan_video_gguf",
        "44",
        __doc__,
        prepare_server,
        seed_nodes=("25",),
        save_node="75",
        encode=partial(encode_webp, fps=24),
        server_module=f"{__package__}.server",
    )
