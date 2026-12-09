"""Evaluate Zero-DCE on the 50 TIMIR photographs on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("keras_zero_dce",),
        benchmark="timir_lowlight",
        settings="config.json",
        judge_pythonpaths={"keras_zero_dce": "/opt/tianyi/transformers-4.57"},
        judge_device_map="cpu",
        judge_fast_processor=True,
    )
