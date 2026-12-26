"""Score the 50 AnyEdit material-transfer pairs on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("qwen_2509_material_transfer",),
        benchmark="anyedit_material",
        judge_device_map="auto",
        judge_pythonpaths={"qwen_2509_material_transfer": "/opt/tianyi/imgedit-judge"},
    )
