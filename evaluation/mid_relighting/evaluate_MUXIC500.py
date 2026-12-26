"""Evaluate the 50 real multi-illumination relighting cases on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("qwen_multi_angle_lighting",),
        benchmark="mid_relighting",
        judge_device_map="auto",
        judge_pythonpaths={
            "qwen_multi_angle_lighting": "/opt/tianyi/imgedit-judge:/opt/tianyi/qwen-edit:/opt/tianyi/accelerate-1.15",
        },
    )
