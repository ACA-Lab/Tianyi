"""Evaluate BlenderLLM on CADBench with a MetaX C500."""

import os

from evaluate import ROOT, main

if __name__ == "__main__":
    main(
        launcher=ROOT / "tianyi/platforms/MUXI_C500/blenderllm/run.sh",
        image=os.environ.get("TIANYI_MUXI_IMAGE", "tianyi:muxic500"),
    )
