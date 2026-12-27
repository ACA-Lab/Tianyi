"""Score colorization of 50 Pepper&Carrot pages on Ascend 910B."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="peppercarrot_color",
        ascend=True,
        judge_pythonpaths={"klein_manga_colorization": "/opt/comfy-qwen:/opt/sd15"},
    )
