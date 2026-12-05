"""Run the two-stage FuzzyHazel workflow on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    os.environ["TIANYI_MLU_FUZZYHAZEL"] = "1"
    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    config["server_args"].extend(
        (
            "--base-directory",
            work,
            "--async-offload",
            "2",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "fuzzyhazel"
    run_text_workflow(
        model,
        "3",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("6", "13"),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
    )
