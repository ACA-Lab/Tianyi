"""Generate images with the Dedistilled Mix Tuned FLUX Dev FP8 checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "flux_dev_dedistilled_mix_fp8"


def prepare_server(work, config):
    config["server_args"].extend(("--bf16-vae", "--fp16-text-enc"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("7",),
        save_node="13",
        output_prefix="image",
    )
