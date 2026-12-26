"""Run the SD 3.5 Large Turbo F16 workflow on MLU590."""

import os

from tianyi.models.sd35_large_turbo_f16.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    # The shared GGUF launcher enables TF32 for FLUX matrix products.
    os.environ["TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE"] = "0"
    main(
        prepare_adapter=prepare_gguf_server,
        server_module="tianyi.platforms.MLU_590.sd35_large_turbo_f16.server",
    )
