"""Evaluate paired editing on PST50 with MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=(
            "qwen_light_migration",
            "qwen_2511_style_transfer",
            "qwen_2511_color_grade_transfer",
        ),
        benchmark="pst50",
        settings="pst50.json",
        judge_pythonpaths={
            "qwen_light_migration": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_2511_style_transfer": "/opt/tianyi/qwen-edit:/opt/tianyi/diffusers-0.36",
            "qwen_2511_color_grade_transfer": (
                "/opt/tianyi/imgedit-judge:/opt/tianyi/tokenizers-0.21.2:"
                "/opt/tianyi/transformers-4.51"
            ),
        },
        judge_device_map="auto",
    )
