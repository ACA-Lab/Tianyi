"""Generate video from the LTX-2.3 MLX FP16 weights on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx23_mlx_fp16_cuda.pack import resolve_component
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    (work / "custom_nodes/mlx_sampling.py").symlink_to(
        Path(__file__).with_name("sampling.py")
    )
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "ltx23_mlx_fp16_cuda",
        "4",
        __doc__,
        prepare_server,
        seed_nodes=("12", "35"),
        resolve=resolve_component,
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
    )
