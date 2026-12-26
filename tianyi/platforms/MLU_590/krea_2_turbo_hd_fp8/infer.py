"""Generate an image with the mixed FP8 Krea 2 Turbo HD checkpoint on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/krea_2_turbo_hd_fp8",
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="krea",
        server_module="tianyi.platforms.MLU_590.krea_2_turbo_hd_fp8.server",
    )
