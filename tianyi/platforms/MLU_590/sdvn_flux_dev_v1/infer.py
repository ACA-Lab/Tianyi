"""Generate images with StableDiffusionVN FLUX Dev v1 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "sdvn_flux_dev_v1"


def prepare_server(work, config):
    config["server_args"].extend(("--bf16-vae", "--fp16-text-enc"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "69",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("44",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
