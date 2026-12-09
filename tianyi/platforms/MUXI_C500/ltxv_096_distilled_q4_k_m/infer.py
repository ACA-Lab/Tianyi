"""Animate a reference image with LTXV 0.9.6 Distilled Q4_K_M on MetaX C500."""

import json
from pathlib import Path

from tianyi.platforms.MUXI_C500.ltxv_gguf import run_ltxv_gguf

ROOT = Path(__file__).resolve().parent


def load_workflow(config):
    config["custom_nodes"] = str(ROOT / "nodes")
    model = ROOT.parents[2] / "models" / ROOT.name
    return config, json.loads((model / "workflow.json").read_text())


if __name__ == "__main__":
    run_ltxv_gguf(
        ROOT.name,
        __doc__,
        load_workflow=load_workflow,
        custom_nodes=("ltxv_a100_lcm",),
    )
