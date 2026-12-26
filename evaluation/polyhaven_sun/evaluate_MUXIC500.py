"""Evaluate 50 Poly Haven sun-direction edits on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("klein_sun_direction",),
        benchmark="polyhaven_sun",
        judge_device_map="auto",
        judge_pythonpaths={
            "klein_sun_direction": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
        },
    )
