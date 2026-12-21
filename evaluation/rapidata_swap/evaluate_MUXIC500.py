"""Evaluate Smart Character Swap on the 50 Rapidata pairs on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/benchmark-data"
    main(
        models=("klein_smart_character_swap",),
        benchmark="rapidata_swap",
        judge_device_map="auto",
        judge_pythonpaths={
            "klein_smart_character_swap": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
    )
