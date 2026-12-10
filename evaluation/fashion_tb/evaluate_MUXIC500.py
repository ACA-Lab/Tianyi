"""Evaluate 50 unpaired Fashion-TB outfits on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("qwen_tryon_alpha",),
        benchmark="fashion_tb",
        settings="fashion_tb.json",
        judge_pythonpaths={
            "qwen_tryon_alpha": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
        },
        judge_sdpa=True,
    )
