"""Generate OrangeMixs AOM3A1B images on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/orange_mixs_aom3a1b",
        "3",
        __doc__,
        prepare_native_server,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.orange_mixs_aom3a1b.server",
    )
