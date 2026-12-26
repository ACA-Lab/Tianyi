"""Generate images with BigLoveKlein1 FP8 on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "biglove_klein_1_fp8"


def prepare_server(work, config):
    from tianyi.models.biglove_klein_1_fp8.infer import prepare_qwen

    prepare_qwen(work, config)
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    config["server_args"].extend(("--bf16-vae", "--fp16-text-enc"))
    headless_server(work, config)


if __name__ == "__main__":
    os.environ.setdefault("TMPDIR", "/outputs")
    run_text_workflow(
        MODEL,
        "6",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("25",),
        save_node="9",
        output_prefix="image",
    )
