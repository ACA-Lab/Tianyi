"""Replace a head with the merged FLUX.2 Klein 9B Blitz BFS checkpoint."""

import json
from pathlib import Path

from tianyi.models.bfs_head_swap.infer import run_head_swap

HERE = Path(__file__).resolve().parent


def load_workflow(config):
    base = HERE.parent / "bfs_head_swap" / "workflow.json"
    graph = json.loads(base.read_text())
    graph["118"]["inputs"]["unet_name"] = config["models"][0]["filename"]
    graph["123"]["inputs"]["model"] = ["118", 0]
    graph["122"]["inputs"]["steps"] = 5
    graph["125"]["inputs"]["sampler_name"] = "euler"
    del graph["133"]
    return config, graph


if __name__ == "__main__":
    run_head_swap(HERE, __doc__, load_workflow=load_workflow)
