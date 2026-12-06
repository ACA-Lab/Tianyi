"""Evaluate paired editing on PST50 with MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("qwen_light_migration",),
        benchmark="pst50",
        settings="pst50.json",
        judge_env={
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
        judge_device_map="auto",
    )
