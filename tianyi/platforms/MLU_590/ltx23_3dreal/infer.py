"""Restyle a Kubric video with LTX-2.3 3DREAL on MLU590."""

import os

from tianyi.models.ltx23_3dreal.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(("--bf16-unet", "--async-offload", "2"))


if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    main(prepare_adapter=prepare_server)
