"""Evaluate the synchronized PaintUnicorn perspective-repair task."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        ascend=True,
        judge_pythonpaths={"qwen_gaussian_splash": "/opt/comfy-qwen:/opt/sd15"},
        benchmark="paintunicorn",
    )
