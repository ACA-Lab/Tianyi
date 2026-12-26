"""Evaluate synchronized PaintUnicorn perspective repair on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("qwen_gaussian_splash",),
        benchmark="paintunicorn",
        judge_pythonpaths={
            "qwen_gaussian_splash": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
        },
    )
