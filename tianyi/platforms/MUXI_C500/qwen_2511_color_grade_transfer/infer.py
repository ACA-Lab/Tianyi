"""Transfer color grading between two images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.qwen_2511_color_grade_transfer.infer", run_name="__main__"
    )
