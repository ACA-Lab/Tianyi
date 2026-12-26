"""Evaluate TryOffAnyone with the paired VITON-HD garments on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("tryoffanyone",),
        benchmark="tryoffanyone",
        judge_device_map="auto",
        judge_pythonpaths={
            "tryoffanyone": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57"
        },
    )
