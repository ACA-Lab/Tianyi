"""Evaluate 50 unpaired Fashion-TB outfits on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    models = ("qwen_tryon_alpha", "klein_virtual_tryon")
    main(
        models=models,
        benchmark="fashion_tb",
        settings="fashion_tb.json",
        judge_pythonpaths={
            model: "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57"
            for model in models
        },
    )
