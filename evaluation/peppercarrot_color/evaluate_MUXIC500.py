"""Score reference-based colorization on 50 Pepper&Carrot pages from C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("klein_manga_colorization",),
        benchmark="peppercarrot_color",
        judge_pythonpaths={
            "klein_manga_colorization": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
    )
