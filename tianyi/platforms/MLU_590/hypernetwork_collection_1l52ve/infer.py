"""Generate images with the 1l52ve hypernetwork on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = (
    Path(__file__).resolve().parents[3] / "models" / "hypernetwork_collection_1l52ve"
)


def prepare_server(work, config):
    os.environ.update(
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        TIANYI_MLU_LTX_CNNL_TF32="1",
    )
    config["server_args"].extend(("--fp16-unet", "--fp16-text-enc", "--bf16-vae"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "3",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="hypernetwork",
    )
