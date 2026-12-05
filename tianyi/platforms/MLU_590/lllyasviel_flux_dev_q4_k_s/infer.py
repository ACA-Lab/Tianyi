"""Generate images with FLUX.1 Dev Q4_K_S on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/lllyasviel_flux_dev_q4_k_s"


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


def load_workflow(config):
    for spec in config["models"]:
        if spec["folder"] == "vae":
            spec.update(
                repo_id="AI-ModelScope/FLUX.1-dev",
                modelscope_revision="a23b462e3c4e0923fa80e4a077d0f60c42825316",
                sha256="afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
            )
            spec.pop("revision")
    config["custom_nodes"] = "/opt/tianyi/comfy-gguf/custom_nodes"
    config["server_args"].extend(("--highvram", "--disable-async-offload"))
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        load_workflow=load_workflow,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_prefix="image",
    )
