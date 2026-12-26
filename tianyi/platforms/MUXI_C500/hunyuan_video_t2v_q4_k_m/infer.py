"""Generate a video with HunyuanVideo T2V Q4_K_M on MetaX C500."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.hunyuan_video_t2v_q4_k_m import infer
from tianyi.models.ltxv_webp import encode_webp

MODEL_DIR = Path(infer.__file__).parent


def load_workflow(config):
    config["custom_nodes"] = [
        "/opt/tianyi/calcuis-nodes",
        str(Path(__file__).resolve().with_name("nodes")),
    ]
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "4",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(encode_webp, fps=16),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "calcuis-gguf",
            "ComfyUI-GGUF",
            "hunyuan_projection.py",
        ),
    )
