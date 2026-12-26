"""Evaluate FLUX-Text on the 50 VDEBench word-fill tasks with MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("flux_text",),
        benchmark="vde_wordfill",
        judge_device_map="auto",
        judge_pythonpaths={
            "flux_text": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
    )
