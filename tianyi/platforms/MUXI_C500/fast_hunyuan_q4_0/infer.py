"""Generate a FastHunyuan Q4_0 video on MetaX C500."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.fast_hunyuan_q4_0 import infer
from tianyi.models.ltxv_webp import encode_webp_h264

MODEL_DIR = Path(infer.__file__).parent


def load_workflow(config):
    platform = Path(__file__).resolve().parent
    config["custom_nodes"] = [
        str(platform.parent / "hunyuan_video_t2v_q4_k_m/nodes"),
        str(platform / "nodes"),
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
        encode=partial(encode_webp_h264, fps=24, preset="veryfast", crf=15),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "hunyuan_projection.py",
            "time_projection.py",
        ),
    )
