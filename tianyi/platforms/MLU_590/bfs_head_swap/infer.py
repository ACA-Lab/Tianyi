"""Run the BFS Head Swap ComfyUI workflow on MLU590."""

import json
import os
from pathlib import Path

from tianyi.models.bfs_head_swap import infer
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

WORKFLOW = Path(infer.__file__).with_name("workflow.json")


def configure_workflow(config):
    config["server_args"].extend(
        [
            "--disable-cuda-malloc",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-triton-backend",
            "--async-offload",
            "2",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "rmbg",
        ]
    )


def load_workflow(config):
    return config, json.loads(WORKFLOW.read_text())


def prepare_server(work, config):
    infer.prepare_rmbg(work, config)
    headless_server(work, config)


def run(model_dir, description, load_graph=load_workflow):
    def load(config):
        configure_workflow(config)
        return load_graph(config)

    # RMBG enables TF32 for the sampler through its matmul precision setting.
    os.environ.pop("TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE", None)
    # Reuse the timm package installed in the shared image.
    os.environ["PYTHONPATH"] = (
        os.environ.get("PYTHONPATH", "") + ":/opt/tianyi/diffbir-v1/deps"
    )
    infer.run_head_swap(
        model_dir,
        description,
        load_workflow=load,
        prepare_adapter=prepare_server,
    )


if __name__ == "__main__":
    run(WORKFLOW.parent, __doc__)
