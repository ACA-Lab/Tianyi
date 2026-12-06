"""Run the original BFS head-swap workflow on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.bfs_head_swap.infer import run_head_swap

MODEL = Path(__file__).parents[3] / "models/bfs_head_swap"
SERVER_ARGS = ("--disable-all-custom-nodes", "--whitelist-custom-nodes", "rmbg")


def load_workflow(config):
    config["server_args"].extend(SERVER_ARGS)
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_head_swap(MODEL, __doc__, load_workflow=load_workflow)
