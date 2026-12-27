"""Evaluate the synchronized PaintUnicorn perspective-repair task."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        ascend=True,
        fast_processor_models={"qwen_gaussian_splash"},
        benchmark="paintunicorn",
    )
