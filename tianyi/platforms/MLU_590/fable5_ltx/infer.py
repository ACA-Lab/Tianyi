"""Generate Fable 5 vintage illustrations on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.fable5_ltx import infer
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    infer.prepare_style(work, config)
    headless_server(work, config)
    config["server_args"].append("--use-pytorch-cross-attention")


if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    run_text_workflow(
        Path(infer.__file__).parent,
        "5",
        __doc__,
        prepare_adapter=prepare_server,
    )
