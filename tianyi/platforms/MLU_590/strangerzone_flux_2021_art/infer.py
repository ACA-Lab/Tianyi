"""Generate images with the FLUX 2021 Art LoRA on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "strangerzone_flux_2021_art"


def prepare_server(work, config):
    os.environ.update(
        OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8"
    )
    config["server_args"].extend(("--bf16-vae", "--fp16-text-enc"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "3",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
    )
