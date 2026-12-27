"""Evaluate BlenderLLM on CADBench with the reviewed 910B scripts."""

import json
import os
from pathlib import Path

from evaluate import ROOT, main

if __name__ == "__main__":
    manifest = Path(__file__).with_name("reviewed_ascend910b.json")
    main(
        launcher=ROOT / "tianyi/platforms/Ascend_910B/blenderllm/run.sh",
        image=os.environ.get("TIANYI_ASCEND_IMAGE", "tianyi:ascend910b"),
        reviewed=json.loads(manifest.read_text()),
    )
