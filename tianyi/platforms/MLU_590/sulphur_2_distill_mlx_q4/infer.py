"""Generate a 49-frame Sulphur 2 clip with the MLX Q4 checkpoint on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.sulphur_2_distill_mlx_q4.convert import prepare_checkpoint
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare(work, config):
    prepare_checkpoint(work, config)
    prepare_native_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "sulphur_2_distill_mlx_q4",
        "4",
        __doc__,
        prepare,
        seed_nodes=("12", "35"),
        server_module=f"{__package__}.server",
    )
