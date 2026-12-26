"""Generate a Sulphur 2 Distilled MLX Q4 clip on MetaX C500."""

from pathlib import Path

from tianyi.models.sulphur_2_distill_mlx_q4 import infer

if __name__ == "__main__":
    infer.run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        prepare_adapter=infer.prepare_checkpoint,
        seed_nodes=("12", "35"),
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        ),
    )
