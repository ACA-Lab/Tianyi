"""Generate 25-frame Mochi clips from the calcuis FP8 checkpoints on MLU590."""

from pathlib import Path

from tianyi.models.calcuis_mochi_fp8.infer import encode_rgb
from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/calcuis_mochi_fp8",
        "6",
        __doc__,
        prepare_adapter=prepare_native_server,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="28",
        encode=encode_rgb,
        server_module="tianyi.platforms.MLU_590.calcuis_mochi_fp8.server",
    )
